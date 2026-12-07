// K1: fused RMSNorm forward, fp16 in/out, fp32 stats. Turing (sm_75).
//
// y[r, i] = x[r, i] * rsqrt(mean(x[r, :]^2) + eps) * w[i]
//
// Hot path (reduction + rsqrt + f32->f16x2 pack) is inline PTX; the rest is
// plain CUDA C. Vectorized as 8 halves (float4) per thread per iteration.
//
// Layout: x, y are [rows, N] row-major contiguous fp16; w is [N] fp16.
// Requires N % 8 == 0 and 16B-aligned x, y, w, plus N*2 % 16 == 0 per row.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define T4_BLOCK 256

__device__ __forceinline__ float t4_shfl_down_f32(float v, int off) {
    unsigned u = __float_as_uint(v);
    asm volatile("shfl.sync.down.b32 %0, %1, %2, 0x1f, 0xffffffff;"
                 : "=r"(u) : "r"(u), "r"(off));
    return __uint_as_float(u);
}

__device__ __forceinline__ float t4_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = t4_shfl_down_f32(v, off);
    return v;
}

__device__ __forceinline__ float t4_block_sum(float v, float *smem) {
    const int tid = threadIdx.x;
    v = t4_warp_sum(v);
    if ((tid & 31) == 0) smem[tid >> 5] = v;
    __syncthreads();
    const int nwarp = (blockDim.x + 31) >> 5;
    v = (tid < nwarp) ? smem[tid] : 0.0f;
    if (tid < 32) v = t4_warp_sum(v);
    if (tid == 0) smem[0] = v;
    __syncthreads();
    return smem[0];
}

// Atomic shared-float reduction: different mechanism, used to cross-check the
// two-stage shfl/smem reduction.
__device__ __forceinline__ float t4_block_sum_atomic(float v, float *s) {
    const int tid = threadIdx.x;
    v = t4_warp_sum(v);
    if (tid == 0) *s = 0.0f;
    __syncthreads();
    if ((tid & 31) == 0) atomicAdd(s, v);
    __syncthreads();
    return *s;
}

__device__ __forceinline__ float t4_rsqrt_approx(float v) {
    float r;
    asm volatile("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(v));
    return r;
}

static __device__ __forceinline__ float2 t4_load_h2(const __half2 h) {
    return __half22float2(h);
}

// One CTA per row. 256 threads x 8 halves = 2048 halves per sweep.
extern "C" __global__ void __launch_bounds__(T4_BLOCK, 4)
rmsnorm_fwd_f16_v2(const __half *__restrict__ x,
                __half *__restrict__ y,
                const __half *__restrict__ w,
                int N, float eps) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    const __half *xr = x + (size_t)row * (size_t)N;
    __half *yr = y + (size_t)row * (size_t)N;

    float ss = 0.0f;
    for (int i = (int)threadIdx.x * 8; i < N; i += T4_BLOCK * 8) {
        const float4 v = *reinterpret_cast<const float4 *>(xr + i);
        const __half2 *h = reinterpret_cast<const __half2 *>(&v);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = t4_load_h2(h[k]);
            ss += f.x * f.x + f.y * f.y;
        }
    }
    ss = t4_block_sum(ss, smem);

    const float inv_n = 1.0f / (float)N;
    const float scale = t4_rsqrt_approx(ss * inv_n + eps);

    for (int i = (int)threadIdx.x * 8; i < N; i += T4_BLOCK * 8) {
        const float4 xv = *reinterpret_cast<const float4 *>(xr + i);
        const float4 wv = *reinterpret_cast<const float4 *>(w + i);
        const __half2 *xh = reinterpret_cast<const __half2 *>(&xv);
        const __half2 *wh = reinterpret_cast<const __half2 *>(&wv);
        __half2 out[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 a = t4_load_h2(xh[k]);
            float2 b = t4_load_h2(wh[k]);
            float2 o;
            o.x = a.x * scale * b.x;
            o.y = a.y * scale * b.y;
            out[k] = __floats2half2_rn(o.x, o.y);
        }
        *reinterpret_cast<float4 *>(yr + i) = *reinterpret_cast<const float4 *>(out);
    }
}

// Same math, atomic block reduction (candidate fix).
extern "C" __global__ void __launch_bounds__(T4_BLOCK, 4)
rmsnorm_fwd_f16(const __half *__restrict__ x,
                __half *__restrict__ y,
                const __half *__restrict__ w,
                int N, float eps) {
    __shared__ float ssum;
    const int row = blockIdx.x;
    const __half *xr = x + (size_t)row * (size_t)N;
    __half *yr = y + (size_t)row * (size_t)N;

    float ss = 0.0f;
    for (int i = (int)threadIdx.x * 8; i < N; i += T4_BLOCK * 8) {
        const float4 v = *reinterpret_cast<const float4 *>(xr + i);
        const __half2 *h = reinterpret_cast<const __half2 *>(&v);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = t4_load_h2(h[k]);
            ss += f.x * f.x + f.y * f.y;
        }
    }
    ss = t4_block_sum_atomic(ss, &ssum);

    const float inv_n = 1.0f / (float)N;
    const float scale = t4_rsqrt_approx(ss * inv_n + eps);

    for (int i = (int)threadIdx.x * 8; i < N; i += T4_BLOCK * 8) {
        const float4 xv = *reinterpret_cast<const float4 *>(xr + i);
        const float4 wv = *reinterpret_cast<const float4 *>(w + i);
        const __half2 *xh = reinterpret_cast<const __half2 *>(&xv);
        const __half2 *wh = reinterpret_cast<const __half2 *>(&wv);
        __half2 out[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 a = t4_load_h2(xh[k]);
            float2 b = t4_load_h2(wh[k]);
            float2 o;
            o.x = a.x * scale * b.x;
            o.y = a.y * scale * b.y;
            out[k] = __floats2half2_rn(o.x, o.y);
        }
        *reinterpret_cast<float4 *>(yr + i) = *reinterpret_cast<const float4 *>(out);
    }
}
