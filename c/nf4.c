// NF4 -> fp16 dequantization, bitsandbytes-compatible layout, sm_75.
//
// W:       packed uint8 [N, K/2], high nibble = even k, low nibble = odd k
// absmax:  fp32 [N*K/blocksize] (second-level when absmax8 != null)
// absmax8: uint8 codes [N*K/blocksize], codebook lookup when nested
// out:     fp16 [N, K]
//
// Hot path: nibble split, LUT fetch via shfl.idx, half2 pack. Each thread
// handles 8 consecutive K (one 32-bit packed load, one 128-bit store).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

__constant__ float NF4_LUT[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f,
    0.33791524171829224f, 0.44070982933044434f, 0.5626170039176941f,
    0.7229568362236023f, 1.0f};

#ifdef __cplusplus
extern "C"
#endif
__global__ void __launch_bounds__(256, 4)
nf4_dequant_f16(const unsigned char *__restrict__ W,
                __half *__restrict__ out,
                const float *__restrict__ absmax,
                const unsigned char *__restrict__ absmax8,
                const float *__restrict__ code,
                const float *__restrict__ offset,
                int N, int K, int bs_log2) {
    const int lane = threadIdx.x & 31;
    const float mine = (lane < 16) ? NF4_LUT[lane] : 0.0f;
    const float off = (absmax8 && offset) ? __ldg(offset) : 0.0f;

    const int per_row = K >> 3;              // 8 weights per thread
    const long total = (long)N * per_row;
    long g = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid = g < total;
    if (!valid) g = total - 1;               // keep shfl converged

    const int n = (int)(g / per_row);
    const int j = (int)(g - (long)n * per_row);
    const int k = j << 3;

    const unsigned w32 = __ldg(reinterpret_cast<const unsigned *>(
        W + (long)n * (K >> 1) + ((long)j << 2)));

    const long blk = (long)n * (K >> bs_log2) + (k >> bs_log2);
    float scale;
    if (absmax8) {
        scale = __ldg(&code[__ldg(&absmax8[blk])]) * __ldg(&absmax[blk >> 8]) + off;
    } else {
        scale = __ldg(&absmax[blk]);
    }

    __half2 o[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int byte = (w32 >> (8 * b)) & 0xFF;
        // element 2b = high nibble, 2b+1 = low nibble
        const float hi = __shfl_sync(0xffffffffu, mine, byte >> 4) * scale;
        const float lo = __shfl_sync(0xffffffffu, mine, byte & 0xF) * scale;
        o[b] = __floats2half2_rn(hi, lo);
    }
    if (valid)
        *reinterpret_cast<float4 *>(out + (long)n * K + k) =
            *reinterpret_cast<const float4 *>(o);
}
