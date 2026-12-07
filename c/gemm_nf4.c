// Fused NF4-weight GEMM, plain-C reference / portable fallback for ptx/gemm_nf4.ptx.
//
//   C[M,N] = A[M,K] @ B[N,K]^T
//   A : fp16 row-major [M,K]
//   B : NF4 packed uint8 [N,K/2], high nibble = even k, low = odd k
//   C : fp16 row-major [M,N]
//
// This file is C. No lambdas, no auto, no templates, no classes, no operator
// overloading, no references -- it is valid in the C subset of CUDA C.
//
// It is structurally identical to ptx/gemm_nf4.ptx (same tiling, same STAGE
// loop, same register roles) so the two can be diffed against each other
// rather than trusted. The one difference: this version tolerates ragged K,
// while the hand-written PTX requires K % 32 == 0.
//
// The shipped fast path is the .ptx file, assembled by ptxas. This exists so
// there is something portable to check it against.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define K_TILE 32   // halves of K staged per smem tile
#define S_ROW 40    // halves per smem row (80 B) -> eight distinct 16 B
                    // segments for rows 0..7: ldmatrix-free of bank conflicts

__device__ __constant__ float GEMM_NF4_LUT[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f,
    0.33791524171829224f, 0.44070982933044434f, 0.5626170039176941f,
    0.7229568362236023f, 1.0f};

typedef struct {
    uint4 a;      // 8 halves of A
    unsigned b;   // 8 packed NF4 weights
} prefetch_t;

__device__ __forceinline__ unsigned h2u_(__half2 h) {
    unsigned u;
    __builtin_memcpy(&u, &h, 4);
    return u;
}

// Inline asm is GNU asm, valid in C. These wrap the two instructions that have
// no C intrinsic on sm_75; see the header of ptx/gemm_nf4.ptx.
__device__ __forceinline__ void ldm_x4(unsigned *d, const void *p) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                 "{%0,%1,%2,%3}, [%4];"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a));
}

__device__ __forceinline__ void ldm_x2(unsigned *d, const void *p) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(d[0]), "=r"(d[1])
                 : "r"(a));
}

__device__ __forceinline__ void mma1688(float *c, unsigned a0, unsigned a1,
                                       unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b));
}

// 8 packed nibbles + one scale -> 4 half2 (even k in .x, odd k in .y).
__device__ __forceinline__ uint4 nf4_to_h8(unsigned w32, float scale,
                                           float lane_lut) {
    const unsigned mask = 0xffffffffu;
    uint4 o;
    unsigned *d = (unsigned *)&o;
    int b;
#pragma unroll
    for (b = 0; b < 4; ++b) {
        const unsigned byte = (w32 >> (8 * b)) & 0xFFu;
        const float hi = __shfl_sync(mask, lane_lut, (int)(byte >> 4)) * scale;
        const float lo = __shfl_sync(mask, lane_lut, (int)(byte & 0xFu)) * scale;
        d[b] = h2u_(__floats2half2_rn(hi, lo));
    }
    return o;
}

// ---------------------------------------------------------------- staging

__device__ __forceinline__ void fetch_tile(const __half *A,
                                           const unsigned char *B, int m_tile,
                                           int n_tile, int srow, int skw,
                                           int M, int N, int K, int kk,
                                           prefetch_t *pf, int *b_ok) {
    const int k_a = kk + skw;
    const int m = m_tile + srow;
    const int n = n_tile + srow;

    if (m < M && k_a + 8 <= K)
        pf->a = *(const uint4 *)(A + (long)m * K + k_a);
    else {
        int h;
        __half *pa = (__half *)&pf->a;
#pragma unroll
        for (h = 0; h < 8; ++h) {
            const int k = k_a + h;
            pa[h] = (m < M && k < K) ? A[(long)m * K + k] : __ushort_as_half(0);
        }
    }

    *b_ok = (n < N && k_a + 8 <= K);
    pf->b = *b_ok ? *(const unsigned *)(B + (long)n * (K >> 1) + (k_a >> 1)) : 0u;
}

__device__ __forceinline__ void store_tile(__half *sA, __half *sB, int buf,
                                           int kk, int srow, int skw,
                                           int n_tile, int N, int K,
                                           int bs_log2, const float *absmax,
                                           const unsigned char *absmax8,
                                           const float *code,
                                           const float *offset, float lane_lut,
                                           prefetch_t pf, int b_ok) {
    *(uint4 *)(sA + buf * 64 * S_ROW + srow * S_ROW + skw) = pf.a;

    const int n = n_tile + srow;
    float scale = 0.0f;
    if (b_ok) {
        const long blk = (long)n * (K >> bs_log2) + ((kk + skw) >> bs_log2);
        scale = absmax8 ? __ldg(&code[__ldg(&absmax8[blk])]) *
                              __ldg(&absmax[blk >> 8]) + __ldg(offset)
                        : __ldg(&absmax[blk]);
    }
    *(uint4 *)(sB + buf * 64 * S_ROW + srow * S_ROW + skw) =
        nf4_to_h8(pf.b, scale, lane_lut);
}

// ---------------------------------------------------------------- kernel

#ifdef __cplusplus
extern "C"
#endif
__global__ void __launch_bounds__(256, 3)
gemm_nf4_f16(const __half *__restrict__ A, const unsigned char *__restrict__ B,
             __half *__restrict__ C, const float *__restrict__ absmax,
             const unsigned char *__restrict__ absmax8,
             const float *__restrict__ code, const float *__restrict__ offset,
             int M, int N, int K, int bs_log2) {
    __shared__ __half sA[2 * 64 * S_ROW];
    __shared__ __half sB[2 * 64 * S_ROW];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp & 1;    // 2 warps along M
    const int wn = warp >> 1;   // 4 warps along N

    const int n_tile = blockIdx.x * 64;
    const int m_tile = blockIdx.y * 64;
    const int srow = tid >> 2;
    const int skw = (tid & 3) << 3;

    const float lane_lut = (lane < 16) ? GEMM_NF4_LUT[lane] : 0.0f;

    float acc[4][4];
    int i, j, l;
#pragma unroll
    for (i = 0; i < 4; ++i)
#pragma unroll
        for (l = 0; l < 4; ++l) acc[i][l] = 0.0f;

    // ldmatrix lane -> smem row/col maps (PTX ISA Fig.107 fragment layout).
    const int arow = lane & 15;
    const int akof = (lane >> 4) << 3;
    const int brow = lane & 7;
    const int bgrp = (lane >> 3) & 1;

    prefetch_t pf;
    int b_ok;
    int kk = 0, buf = 0;

    fetch_tile(A, B, m_tile, n_tile, srow, skw, M, N, K, 0, &pf, &b_ok);

    for (;;) {
        store_tile(sA, sB, buf, kk, srow, skw, n_tile, N, K, bs_log2, absmax,
                   absmax8, code, offset, lane_lut, pf, b_ok);
        __syncthreads();

        const int nk = kk + K_TILE;
        const int has_next = nk < K;
        if (has_next)
            fetch_tile(A, B, m_tile, n_tile, srow, skw, M, N, K, nk, &pf,
                       &b_ok);

        // compute the staged tile: two k16 sub-steps
        {
            int k16;
            for (k16 = 0; k16 < K_TILE; k16 += 16) {
                unsigned a0[4], a1[4];
                unsigned b0, b1, b2, b3;

                const __half *pa = sA + buf * 64 * S_ROW +
                                   (wm * 32 + arow) * S_ROW + k16 + akof;
                const __half *pa1 = sA + buf * 64 * S_ROW +
                                    (wm * 32 + 16 + arow) * S_ROW + k16 + akof;
                const __half *pb0 = sB + buf * 64 * S_ROW +
                                    (wn * 16 + bgrp * 8 + brow) * S_ROW + k16;

                ldm_x4(a0, pa);
                ldm_x4(a1, pa1);
                ldm_x2(&b0, pb0);
                ldm_x2(&b1, pb0 + 8);
                ldm_x2(&b2, pb0 + 16);
                ldm_x2(&b3, pb0 + 24);

                mma1688(acc[0], a0[0], a0[1], b0);
                mma1688(acc[1], a0[0], a0[1], b1);
                mma1688(acc[2], a1[0], a1[1], b0);
                mma1688(acc[3], a1[0], a1[1], b1);
                mma1688(acc[0], a0[2], a0[3], b2);
                mma1688(acc[1], a0[2], a0[3], b3);
                mma1688(acc[2], a1[2], a1[3], b2);
                mma1688(acc[3], a1[2], a1[3], b3);
            }
        }

        __syncthreads();
        if (!has_next) break;
        kk = nk;
        buf ^= 1;
    }

    // ---- epilogue: c frag (m16n8) -> C fp16 ----
    {
        const int erow = lane >> 2;
        const int ecol = (lane & 3) << 1;
        for (i = 0; i < 2; ++i) {
            const int m0 = m_tile + wm * 32 + i * 16 + erow;
            for (j = 0; j < 2; ++j) {
                const int n0 = n_tile + wn * 16 + j * 8 + ecol;
                const int f = i * 2 + j;
                if (m0 < M && n0 + 1 < N) {
                    *(unsigned *)(C + (long)m0 * N + n0) =
                        h2u_(__floats2half2_rn(acc[f][0], acc[f][1]));
                    *(unsigned *)(C + (long)(m0 + 8) * N + n0) =
                        h2u_(__floats2half2_rn(acc[f][2], acc[f][3]));
                }
            }
        }
    }
}
