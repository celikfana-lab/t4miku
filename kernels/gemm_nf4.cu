// Fused NF4-weight GEMM for sm_75 (Tesla T4). Warp-level inner loop is
// hand-written PTX; everything cold (index math, guards, epilogue addressing)
// is plain CUDA C on purpose.
//
//   C[M,N] = A[M,K] @ B[N,K]^T
//   A : fp16, row-major [M,K]
//   B : NF4,  packed uint8 [N,K/2], high nibble = even k, low = odd k
//   C : fp16, row-major [M,N]
//
// Why this file is PTX and nf4.cu is not:
//   * mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 - no sm_75 C intrinsic
//     pins the fragment layout. wmma only exposes m16n16k16 and burns registers
//     reshuffling to it. m16n8k8 is the widest f32-accumulate shape Turing has
//     (m16n8k16 is sm_80+).
//   * ldmatrix.sync.aligned.m8n8.x4.shared.b16 - PTX ISA: "Requires sm_75 or
//     higher". No C intrinsic exists at all. It pulls a 16x16 half tile into
//     the exact mma A fragment in ONE instruction per warp, versus 8x LDS.32
//     plus a manual bank-conflict swizzle. This is the whole point.
//   * .reuse and register double-buffering need explicit allocation control.
//
// Dequantization is fused into the global->shared stage, so B is never
// materialized in fp16 in DRAM: we read K/2 bytes per row instead of 2K.
//
// Tiling: 64x64 block, 256 threads / 8 warps, warp grid 2x4, warp tile 32x16.
// Per k8 step a warp issues 4 mma (2 m-frags x 2 n-frags) and, per k16 step,
// 2x ldmatrix.x4 (A) + 2x ldmatrix.x2 (B) = 4 smem instructions. 8 mma : 4 lds.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define K_TILE 32   // halves of K staged per smem tile
#define S_ROW 40    // halves per smem row (80 B). Chosen so rows 0..7 land in
                    // distinct 128 B/16 B segments: no ldmatrix conflicts.

__constant__ float GEMM_NF4_LUT[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f,
    0.33791524171829224f, 0.44070982933044434f, 0.5626170039176941f,
    0.7229568362236023f, 1.0f};

__device__ __forceinline__ unsigned h2u(__half2 h) {
    unsigned u;
    __builtin_memcpy(&u, &h, 4);
    return u;
}

// ---------------------------------------------------------------- PTX layer

__device__ __forceinline__ unsigned s_addr(const void *p) {
    return (unsigned)__cvta_generic_to_shared(p);
}

// Four 8x8 b16 matrices -> four warp-wide regs = one m16k16 A fragment pair.
__device__ __forceinline__ void ldm_x4(unsigned &r0, unsigned &r1,
                                       unsigned &r2, unsigned &r3,
                                       const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                 "{%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(s_addr(p)));
}

// Two 8x8 b16 matrices -> two b-operands (two n8 fragments at fixed k8).
__device__ __forceinline__ void ldm_x2(unsigned &r0, unsigned &r1,
                                       const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r0), "=r"(r1)
                 : "r"(s_addr(p)));
}

__device__ __forceinline__ void mma_m16n8k8(float *c, unsigned a0, unsigned a1,
                                            unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b));
}

__device__ __forceinline__ float ex2_approx(float v) {
    float e;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(v));
    return e;
}

// --------------------------------------------------------------- dequant

// 8 packed nibbles + one scale -> 4 half2 (even k in .x, odd k in .y).
__device__ __forceinline__ uint4 nf4_to_h8(unsigned w32, float scale,
                                           float lane_lut) {
    const unsigned mask = 0xffffffffu;
    uint4 o;
    unsigned *d = reinterpret_cast<unsigned *>(&o);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const unsigned byte = (w32 >> (8 * b)) & 0xFFu;
        const float hi = __shfl_sync(mask, lane_lut, byte >> 4) * scale;
        const float lo = __shfl_sync(mask, lane_lut, byte & 0xFu) * scale;
        d[b] = h2u(__floats2half2_rn(hi, lo));
    }
    return o;
}

// ---------------------------------------------------------------- kernel

extern "C" __global__ void __launch_bounds__(256, 3)
gemm_nf4_f16(const __half *__restrict__ A, const unsigned char *__restrict__ B,
             __half *__restrict__ C, const float *__restrict__ absmax,
             const unsigned char *__restrict__ absmax8,
             const float *__restrict__ code, const float *__restrict__ offset,
             int M, int N, int K, int bs_log2) {
    __shared__ __half sA[2][64 * S_ROW];
    __shared__ __half sB[2][64 * S_ROW];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp & 1;         // 2 warps along M
    const int wn = warp >> 1;        // 4 warps along N

    const int n_tile = blockIdx.x * 64;
    const int m_tile = blockIdx.y * 64;
    const int srow = tid >> 2;       // 0..63 : one output row per 4 threads
    const int skw = (tid & 3) << 3;  // 0,8,16,24 : 8 halves of K per thread

    // LUT broadcast: lanes 0..15 hold the 16 NF4 codes; shfl.idx indexes them.
    const float lane_lut = (lane < 16) ? GEMM_NF4_LUT[lane] : 0.0f;
    const float off = (absmax8 && offset) ? __ldg(offset) : 0.0f;

    // ---- global -> smem staging (dequant fused in) ----
    unsigned pa[4], pb[1];
    bool a_ok, b_ok;

    auto fetch = [&](int kk) {
        const int k_a = kk + skw;
        const int m = m_tile + srow;
        a_ok = (m < M) && (k_a + 8 <= K);
        if (a_ok)
            *reinterpret_cast<uint4 *>(pa) = *reinterpret_cast<const uint4 *>(
                A + (long)m * K + k_a);
        else {
            uint4 z = {0u, 0u, 0u, 0u};
            if (m < M) {
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const int k = k_a + h;
                    reinterpret_cast<__half *>(pa)[h] =
                        (k < K) ? A[(long)m * K + k] : __ushort_as_half(0);
                }
            } else {
                *reinterpret_cast<uint4 *>(pa) = z;
            }
        }

        const int k_b = kk + skw;
        const int n = n_tile + srow;
        b_ok = (n < N) && (k_b + 8 <= K);
        if (b_ok)
            pb[0] = *reinterpret_cast<const unsigned *>(B + (long)n * (K >> 1) +
                                                       (k_b >> 1));
        else
            pb[0] = 0u;
    };

    auto store = [&](int buf, int kk) {
        uint4 v = *reinterpret_cast<uint4 *>(pa);
        *reinterpret_cast<uint4 *>(sA[buf] + srow * S_ROW + skw) = v;

        const int n = n_tile + srow;
        float scale = 0.0f;
        if (b_ok) {
            const long blk = (long)n * (K >> bs_log2) + ((kk + skw) >> bs_log2);
            scale = absmax8
                        ? __ldg(&code[__ldg(&absmax8[blk])]) *
                                  __ldg(&absmax[blk >> 8]) + off
                        : __ldg(&absmax[blk]);
        }
        uint4 d = nf4_to_h8(pb[0], scale, lane_lut);
        *reinterpret_cast<uint4 *>(sB[buf] + srow * S_ROW + skw) = d;
    };

    // ldmatrix lane -> smem row/col maps (PTX ISA Fig. 107 fragment layout).
    const int arow = lane & 15;
    const int akof = (lane >> 4) << 3;   // 0 or 8
    const int brow = lane & 7;
    const int bgrp = (lane >> 3) & 1;

    float acc[2][2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int l = 0; l < 4; ++l) acc[i][j][l] = 0.0f;

    fetch(0);
    store(0, 0);
    __syncthreads();

    int buf = 0;
    for (int kk = 0; kk < K; kk += K_TILE) {
        const int nk = kk + K_TILE;
        if (nk < K) fetch(nk);   // issue globals early; latency hidden by mma

        // ---- compute the staged tile: 2 k16 steps over K_TILE=32 ----
#pragma unroll
        for (int k16 = 0; k16 < K_TILE; k16 += 16) {
            unsigned a[2][4];
            ldm_x4(a[0][0], a[0][1], a[0][2], a[0][3],
                   &sA[buf][(wm * 32 + arow) * S_ROW + k16 + akof]);
            ldm_x4(a[1][0], a[1][1], a[1][2], a[1][3],
                   &sA[buf][(wm * 32 + 16 + arow) * S_ROW + k16 + akof]);

            unsigned b0, b1, b2, b3;
            ldm_x2(b0, b1,
                   &sB[buf][(wn * 16 + bgrp * 8 + brow) * S_ROW + k16]);
            ldm_x2(b2, b3,
                   &sB[buf][(wn * 16 + bgrp * 8 + brow) * S_ROW + k16 + 8]);

            // a[i] = {aI(k0), aI(k1), aII(k0), aII(k1)} for m-frag i
            mma_m16n8k8(acc[0][0], a[0][0], a[0][1], b0);
            mma_m16n8k8(acc[0][1], a[0][0], a[0][1], b1);
            mma_m16n8k8(acc[1][0], a[1][0], a[1][1], b0);
            mma_m16n8k8(acc[1][1], a[1][0], a[1][1], b1);
            mma_m16n8k8(acc[0][0], a[0][2], a[0][3], b2);
            mma_m16n8k8(acc[0][1], a[0][2], a[0][3], b3);
            mma_m16n8k8(acc[1][0], a[1][2], a[1][3], b2);
            mma_m16n8k8(acc[1][1], a[1][2], a[1][3], b3);
        }

        __syncthreads();
        if (nk < K) store(buf ^ 1, nk);
        __syncthreads();
        buf ^= 1;
    }

    // ---- epilogue: c frag (m16n8) -> C fp16 ----
    // lane holds c0,c1 = row tid/4, n = 2*(lane%4); c2,c3 = row tid/4+8.
    const int erow = lane >> 2;
    const int ecol = (lane & 3) << 1;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int m0 = m_tile + wm * 32 + i * 16 + erow;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n0 = n_tile + wn * 16 + j * 8 + ecol;
            if (m0 < M && n0 + 1 < N) {
                *reinterpret_cast<unsigned *>(C + (long)m0 * N + n0) =
                    h2u(__floats2half2_rn(acc[i][j][0], acc[i][j][1]));
                *reinterpret_cast<unsigned *>(C + (long)(m0 + 8) * N + n0) =
                    h2u(__floats2half2_rn(acc[i][j][2], acc[i][j][3]));
            }
        }
    }
}
