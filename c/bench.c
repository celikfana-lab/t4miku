// Register-resident MMA throughput probe: fp32 vs fp16 accumulate, m16n8k8.
// No memory traffic; measures pure tensor-core issue rate.

#include <cuda_runtime.h>

// 4 independent accumulator chains to hide mma latency.
#ifdef __cplusplus
extern "C"
#endif
__global__ void __launch_bounds__(256)
mma_peak_f32(float *out, int iters) {
    unsigned a0 = threadIdx.x, a1 = threadIdx.x + 1u, b0 = threadIdx.x + 2u;
    float c[4][4] = {{0}};
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                : "+f"(c[u][0]), "+f"(c[u][1]), "+f"(c[u][2]), "+f"(c[u][3])
                : "r"(a0), "r"(a1), "r"(b0));
        }
    }
    float s = c[0][0] + c[1][1] + c[2][2] + c[3][3];
    if (s == 12345.678f) out[0] = s;
}

#ifdef __cplusplus
extern "C"
#endif
__global__ void __launch_bounds__(256)
mma_peak_f16(float *out, int iters) {
    unsigned a0 = threadIdx.x, a1 = threadIdx.x + 1u, b0 = threadIdx.x + 2u;
    unsigned c[4][2] = {{0}};
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
                "{%0,%1}, {%2,%3}, {%4}, {%0,%1};"
                : "+r"(c[u][0]), "+r"(c[u][1])
                : "r"(a0), "r"(a1), "r"(b0));
        }
    }
    unsigned s = c[0][0] ^ c[1][1] ^ c[2][0] ^ c[3][1];
    if (s == 0xdeadbeefu) out[0] = 1.0f;
}
