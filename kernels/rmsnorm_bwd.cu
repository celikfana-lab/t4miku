// K1b: RMSNorm backward (dX only; norm weight is frozen in LoRA).
//
// fwd: rstd = rsqrt(mean(x^2)+eps), y = x*rstd*w
// bwd: dz = dy*w ; c = sum(dz*x) ; dx = rstd*dz - (c*rstd^3/N)*x
//
// Needs rstd saved by the forward pass (one fp32 per row).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define T4_BLOCK 256

__device__ __forceinline__ float t4b_shfl_down(float v, int off) {
    unsigned u = __float_as_uint(v);
    asm volatile("shfl.sync.down.b32 %0, %1, %2, 0x1f, 0xffffffff;"
                 : "=r"(u) : "r"(u), "r"(off));
    return __uint_as_float(u);
}

__device__ __forceinline__ float t4b_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = t4b_shfl_down(v, off);
    return v;
}

__device__ __forceinline__ float t4b_block_sum(float v, float *smem) {
    const int tid = threadIdx.x;
    v = t4b_warp_sum(v);
    if ((tid & 31) == 0) smem[tid >> 5] = v;
    __syncthreads();
    const int nwarp = (blockDim.x + 31) >> 5;
    v = (tid < nwarp) ? smem[tid] : 0.0f;
    if (tid < 32) v = t4b_warp_sum(v);
    if (tid == 0) smem[0] = v;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float t4b_rsqrt(float v) {
    float r;
    asm volatile("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(v));
    return r;
}

__device__ __forceinline__ void t4b_load8(const __half *src, float *v) {
    const float4 raw = *reinterpret_cast<const float4 *>(src);
    const __half2 *p = reinterpret_cast<const __half2 *>(&raw);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __half22float2(p[k]);
        v[2 * k] = f.x;
        v[2 * k + 1] = f.y;
    }
}

__device__ __forceinline__ void t4b_store8(const float *v, __half *dst) {
    __half2 h[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) h[k] = __floats2half2_rn(v[2 * k], v[2 * k + 1]);
    *reinterpret_cast<float4 *>(dst) = *reinterpret_cast<const float4 *>(h);
}

extern "C" __global__ void __launch_bounds__(T4_BLOCK, 4)
rmsnorm_bwd_f16(const __half *__restrict__ dy,
                const __half *__restrict__ x,
                const __half *__restrict__ w,
                const float *__restrict__ rstd,
                __half *__restrict__ dx,
                int N) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    const long base = (long)row * (long)N;
    const __half *xr = x + base, *dyr = dy + base;
    __half *dxr = dx + base;
    const float r = rstd[row];

    float c = 0.0f;
    for (int i = (int)threadIdx.x * 8; i < N; i += T4_BLOCK * 8) {
        float a[8], g[8], wv[8];
        t4b_load8(dyr + i, g);
        t4b_load8(xr + i, a);
        t4b_load8(w + i, wv);
#pragma unroll
        for (int k = 0; k < 8; ++k) c += g[k] * wv[k] * a[k];
    }
    c = t4b_block_sum(c, smem);

    const float k = c * r * r * r / (float)N;
    for (int i = (int)threadIdx.x * 8; i < N; i += T4_BLOCK * 8) {
        float a[8], g[8], wv[8], o[8];
        t4b_load8(dyr + i, g);
        t4b_load8(xr + i, a);
        t4b_load8(w + i, wv);
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = g[j] * wv[j] * r - k * a[j];
        t4b_store8(o, dxr + i);
    }
}
