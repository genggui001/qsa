#include "params.h"
#include "flash_fwd_kernel.h"

using Traits = Flash_fwd_kernel_traits<256, 128, 64, 8, false, false, cutlass::bfloat16_t>;

__global__ void qsa_fwd_kernel(const __grid_constant__ Flash_fwd_params p) {
    FLASH_NAMESPACE::compute_attn<Traits, false, true, false, false, false, true, false, false>(p);
}

extern "C" int qsa_forward(void* q, void* k, void* v, void* out, void* lse, int* cu,
                           void* bits, int batch, int tokens, int maxlen,
                           int heads, int kv_heads, float scale, cudaStream_t stream) {
    Flash_fwd_params p{};
    init_params(p, q, k, v, out, lse, cu, bits, batch, tokens, maxlen, heads, kv_heads, scale);
    constexpr int smem = Traits::kSmemSize;
    CHECK_CUDA(cudaFuncSetAttribute(qsa_fwd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    dim3 grid((maxlen + 127) / 128, batch, heads);
    qsa_fwd_kernel<<<grid, Traits::kNThreads, smem, stream>>>(p);
    return cudaGetLastError();
}
