// K4: fused cross-entropy forward over fp16 logits, one CTA per row.
// Single pass online softmax (running max + rescaled sum); no log_softmax
// tensor materialized. loss = softplus(lse - logit[label]) (stable).
//
// out: lse[row], loss[row] fp32. labels: int32, -100 = ignore.
// Vectorized: 8 halves (128-bit) per thread per step.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define T4_BLOCK 256

__device__ __forceinline__ float t4c_exp(float v) {
    float e;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(v * 1.4426950408889634f));
    return e;
}

__device__ __forceinline__ float t4c_log(float v) {
    float l;
    asm volatile("lg2.approx.f32 %0, %1;" : "=f"(l) : "f"(v));
    return l * 0.6931471805599453f;
}

// merge online-softmax states; identity when one side is empty (s == 0)
__device__ __forceinline__ void t4c_merge(float &m, float &s, float m2, float s2) {
    if (s2 == 0.0f) return;
    if (s == 0.0f) { m = m2; s = s2; return; }
    const float M = m > m2 ? m : m2;
    s = s * t4c_exp(m - M) + s2 * t4c_exp(m2 - M);
    m = M;
}

__device__ __forceinline__ float t4c_softplus(float a) {
    const float t = a > 0.0f ? a : 0.0f;
    const float z = a > 0.0f ? a : -a;
    return t + t4c_log(1.0f + t4c_exp(-z));
}

extern "C" __global__ void __launch_bounds__(T4_BLOCK, 4)
ce_fwd_f16(const __half *__restrict__ logits,
           const int *__restrict__ labels,
           float *__restrict__ lse,
           float *__restrict__ loss,
           int V) {
    __shared__ float sm[32], ss[32];
    const int row = blockIdx.x;
    const __half *lr = logits + (long)row * (long)V;
    const int tid = threadIdx.x;

    float m = -INFINITY, s = 0.0f;
    const int step = T4_BLOCK * 8;
    for (int i = tid * 8; i + 8 <= V; i += step) {
        const float4 raw = *reinterpret_cast<const float4 *>(lr + i);
        const __half2 *p = reinterpret_cast<const __half2 *>(&raw);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __half22float2(p[k]);
            if (f.x > m) { s = s * t4c_exp(m - f.x) + 1.0f; m = f.x; }
            else s += t4c_exp(f.x - m);
            if (f.y > m) { s = s * t4c_exp(m - f.y) + 1.0f; m = f.y; }
            else s += t4c_exp(f.y - m);
        }
    }
    for (int i = (V & ~7) + tid; i < V; i += T4_BLOCK) {
        const float v = __half2float(lr[i]);
        if (v > m) { s = s * t4c_exp(m - v) + 1.0f; m = v; }
        else s += t4c_exp(v - m);
    }

    // warp merge (lane 0 holds the valid result)
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float m2 = m, s2 = s;
        unsigned mu = __float_as_uint(m2), su = __float_as_uint(s2);
        asm volatile("shfl.sync.down.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(mu) : "r"(mu), "r"(off));
        asm volatile("shfl.sync.down.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(su) : "r"(su), "r"(off));
        t4c_merge(m, s, __uint_as_float(mu), __uint_as_float(su));
    }
    if ((tid & 31) == 0) { sm[tid >> 5] = m; ss[tid >> 5] = s; }
    __syncthreads();

    const int nwarp = (blockDim.x + 31) >> 5;
    m = (tid < nwarp) ? sm[tid] : -INFINITY;
    s = (tid < nwarp) ? ss[tid] : 0.0f;
    if (tid < 32) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            unsigned mu = __float_as_uint(m), su = __float_as_uint(s);
            asm volatile("shfl.sync.down.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(mu) : "r"(mu), "r"(off));
            asm volatile("shfl.sync.down.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(su) : "r"(su), "r"(off));
            t4c_merge(m, s, __uint_as_float(mu), __uint_as_float(su));
        }
    }
    if (tid == 0) {
        const float L = m + t4c_log(s);
        lse[row] = L;
        const int lab = labels[row];
        loss[row] = (lab == -100) ? 0.0f : t4c_softplus(L - __half2float(lr[lab]));
    }
}
