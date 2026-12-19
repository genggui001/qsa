#include "params.h"
#include "flash_bwd_preprocess_kernel.h"
#include "flash_bwd_kernel.h"

template<bool NoDoubleBuffer>
using BwdTraits = Flash_bwd_kernel_traits<256, 64, 64, 8, 4, 2, 2, false, NoDoubleBuffer, cutlass::bfloat16_t>;
using Traits = BwdTraits<true>;
using BufferedTraits = BwdTraits<false>;

__global__ void qsa_delta_kernel(const Flash_bwd_params p) {
    FLASH_NAMESPACE::compute_dot_do_o<true, Traits>(p);
}

template<typename KernelTraits>
__global__ void qsa_bwd_kernel(const __grid_constant__ Flash_bwd_params p) {
    FLASH_NAMESPACE::compute_dq_dk_dv_seqk_parallel<KernelTraits, false, true, false, false, false, true, false>(p);
}

__global__ void qsa_convert_kernel(const Flash_bwd_params p) {
    FLASH_NAMESPACE::convert_dQ<Traits>(p, 1);
}

// Q double buffering changes only the main kernel's dynamic shared memory.
// The delta and conversion kernels have the same layout on both architectures.
template<typename KernelTraits>
static int launch_bwd(const Flash_bwd_params& p, int maxlen, int batch, int heads, cudaStream_t stream) {
    static_assert(KernelTraits::kNThreads == Traits::kNThreads);
    static_assert(KernelTraits::kSmemdQSize == Traits::kSmemdQSize);
    constexpr int threads = KernelTraits::kNThreads;
    constexpr int smem = KernelTraits::kSmemSize1colblock;
    constexpr int smem_dq = KernelTraits::kSmemdQSize;
    dim3 grid((maxlen + 63) / 64, batch, heads);
    CHECK_CUDA(cudaFuncSetAttribute(qsa_bwd_kernel<KernelTraits>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    CHECK_CUDA(cudaFuncSetAttribute(qsa_convert_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_dq));
    qsa_delta_kernel<<<grid, threads, 0, stream>>>(p);
    CHECK_CUDA(cudaGetLastError());
    qsa_bwd_kernel<KernelTraits><<<grid, threads, smem, stream>>>(p);
    CHECK_CUDA(cudaGetLastError());
    qsa_convert_kernel<<<grid, threads, smem_dq, stream>>>(p);
    return cudaGetLastError();
}

extern "C" int qsa_backward(void* q, void* k, void* v, void* out, void* lse, int* cu, void* bits,
                            void* dout, void* dq, void* dk, void* dv, void* dq_accum, void* delta,
                            int batch, int tokens, int maxlen, int heads, int kv_heads, float scale,
                            cudaStream_t stream) {
    Flash_bwd_params p{};
    init_params(p, q, k, v, out, lse, cu, bits, batch, tokens, maxlen, heads, kv_heads, scale);
    p.do_ptr = dout;
    p.dq_ptr = dq;
    p.dk_ptr = dk;
    p.dv_ptr = dv;
    p.dq_accum_ptr = dq_accum;
    p.dsoftmax_sum = delta;
    // FA2 emits dK/dV per query head. Python reduces groups to the original KV heads.
    p.do_row_stride = p.dq_row_stride = p.dk_row_stride = p.dv_row_stride = heads * 256;
    p.do_head_stride = p.dq_head_stride = p.dk_head_stride = p.dv_head_stride = 256;
    // Follow FA2's hdim256 dispatch: 176 KiB on Hopper, 144 KiB on A100.
    int device, max_smem;
    CHECK_CUDA(cudaGetDevice(&device));
    CHECK_CUDA(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    if (max_smem >= BufferedTraits::kSmemSize1colblock) {
        return launch_bwd<BufferedTraits>(p, maxlen, batch, heads, stream);
    }
    return launch_bwd<Traits>(p, maxlen, batch, heads, stream);
}
