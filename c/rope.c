// K2: fused rotary position embedding (GPT-NeoX / rotate_half), fp16, Turing.
//
// out[..., i]      = x[..., i]      * cos[i] - x[..., i+D/2] * sin[i]
// out[..., i+D/2]  = x[..., i+D/2]  * cos[i] + x[..., i]      * sin[i]
//
// x is [rows, heads, D] contiguous fp16 (rows = batch*seq), cos/sin are
// [rows, D/2] fp32. Each thread owns 8 consecutive dims in the low half and the
// matching 8 in the high half: two 128-bit loads, two 128-bit stores.
// Requires D % 16 == 0 and 16B alignment on every row/head boundary.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define T4_BLOCK 256

__device__ __forceinline__ void t4_pack_store_h8(float *v, __half *dst) {
    __half2 h[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        // sm_75 has no cvt.rn.f16x2.f32 (sm_80+); pack two scalar converts.
        h[k] = __floats2half2_rn(v[2 * k], v[2 * k + 1]);
    }
    *reinterpret_cast<float4 *>(dst) = *reinterpret_cast<const float4 *>(h);
}

__device__ __forceinline__ void t4_load_h8(const __half *src, float *v) {
    const float4 raw = *reinterpret_cast<const float4 *>(src);
    const __half2 *p = reinterpret_cast<const __half2 *>(&raw);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __half22float2(p[k]);
        v[2 * k] = f.x;
        v[2 * k + 1] = f.y;
    }
}

#ifdef __cplusplus
extern "C"
#endif
__global__ void __launch_bounds__(T4_BLOCK, 4)
rope_fwd_f16(const __half *__restrict__ x,
             __half *__restrict__ y,
             const float *__restrict__ cosT,
             const float *__restrict__ sinT,
             int rows, int heads, int D) {
    const int half = D >> 1;
    const int vec = 8;                 // halves per vector op
    const int half_vecs = half / vec;  // vector slots per low half
    const int per_head = D / vec;      // vector slots per head
    const long total = (long)rows * heads * per_head;
    const long vpr = (long)heads * per_head;  // vector slots per row

    for (long idx = (long)blockIdx.x * T4_BLOCK + threadIdx.x; idx < total;
         idx += (long)gridDim.x * T4_BLOCK) {
        const long row = idx / vpr;
        const int rem = (int)(idx - row * vpr);
        const int head = rem / per_head;
        const int slot = rem - head * per_head;
        if (slot >= half_vecs) continue;  // high half handled by its low partner

        const long base = (row * heads + head) * (long)D;
        const __half *x0 = x + base + slot * vec;
        const __half *x1 = x0 + half;
        __half *y0 = y + base + slot * vec;
        __half *y1 = y0 + half;

        float a[8], b[8], c[8], s[8], o0[8], o1[8];
        t4_load_h8(x0, a);
        t4_load_h8(x1, b);
        const float *cp = cosT + row * half + slot * vec;
        const float *sp = sinT + row * half + slot * vec;
        const float4 c0 = *reinterpret_cast<const float4 *>(cp);
        const float4 c1 = *reinterpret_cast<const float4 *>(cp + 4);
        const float4 s0 = *reinterpret_cast<const float4 *>(sp);
        const float4 s1 = *reinterpret_cast<const float4 *>(sp + 4);
        c[0] = c0.x; c[1] = c0.y; c[2] = c0.z; c[3] = c0.w;
        c[4] = c1.x; c[5] = c1.y; c[6] = c1.z; c[7] = c1.w;
        s[0] = s0.x; s[1] = s0.y; s[2] = s0.z; s[3] = s0.w;
        s[4] = s1.x; s[5] = s1.y; s[6] = s1.z; s[7] = s1.w;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            o0[k] = a[k] * c[k] - b[k] * s[k];
            o1[k] = b[k] * c[k] + a[k] * s[k];
        }
        t4_pack_store_h8(o0, y0);
        t4_pack_store_h8(o1, y1);
    }
}
