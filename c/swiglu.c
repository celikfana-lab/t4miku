// K3: fused SwiGLU, fp16 in/out, fp32 math. Turing.
//   y[i] = silu(g[i]) * u[i],  silu(x) = x * sigmoid(x)
// g, u, y are contiguous [n] fp16. 8 halves per thread per iteration.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define T4_BLOCK 256

__device__ __forceinline__ float t4_sigmoid_fast(float x) {
    // 1/(1+exp(-x)) via ex2.approx + rcp.approx (fp32, ~1e-7 rel err)
    float e, r;
    const float t = -x * 1.4426950408889634f;  // -x * log2(e)
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    const float d = 1.0f + e;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return r;
}

#ifdef __cplusplus
extern "C"
#endif
__global__ void __launch_bounds__(T4_BLOCK, 4)
swiglu_fwd_f16(const __half *__restrict__ g,
               const __half *__restrict__ u,
               __half *__restrict__ y,
               long n) {
    const long stride = (long)gridDim.x * T4_BLOCK * 8;
    for (long i = ((long)blockIdx.x * T4_BLOCK + threadIdx.x) * 8; i < n; i += stride) {
        if (i + 8 > n) {  // scalar tail
            for (long j = i; j < n; ++j) {
                float gv = __half2float(g[j]);
                float uv = __half2float(u[j]);
                y[j] = __float2half_rn(gv * t4_sigmoid_fast(gv) * uv);
            }
            continue;
        }
        const float4 gr = *reinterpret_cast<const float4 *>(g + i);
        const float4 ur = *reinterpret_cast<const float4 *>(u + i);
        const __half2 *gh = reinterpret_cast<const __half2 *>(&gr);
        const __half2 *uh = reinterpret_cast<const __half2 *>(&ur);
        __half2 out[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 a = __half22float2(gh[k]);
            float2 b = __half22float2(uh[k]);
            float2 o;
            o.x = a.x * t4_sigmoid_fast(a.x) * b.x;
            o.y = a.y * t4_sigmoid_fast(a.y) * b.y;
            out[k] = __floats2half2_rn(o.x, o.y);
        }
        *reinterpret_cast<float4 *>(y + i) = *reinterpret_cast<const float4 *>(out);
    }
}
