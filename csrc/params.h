#pragma once
#include <cuda_runtime.h>
#include "flash.h"

using namespace FLASH_NAMESPACE;

// Packed varlen, causal BF16, D=256, without dropout or alibi.
inline void init_params(Flash_fwd_params &p, void* q, void* k, void* v,
                        void* out, void* lse, int* cu, void* bits, int batch,
                        int tokens, int maxlen, int heads, int kv_heads, float scale) {
    p.q_ptr = q;
    p.k_ptr = k;
    p.v_ptr = v;
    p.o_ptr = out;
    p.q_row_stride = p.o_row_stride = heads * 256;
    p.k_row_stride = p.v_row_stride = kv_heads * 256;
    p.q_head_stride = p.k_head_stride = p.v_head_stride = p.o_head_stride = 256;
    p.b = batch;
    p.h = heads;
    p.h_k = kv_heads;
    p.h_h_k_ratio = heads / kv_heads;
    p.total_q = tokens;
    p.d = p.d_rounded = 256;
    p.seqlen_q = p.seqlen_k = maxlen;
    p.seqlen_q_rounded = p.seqlen_k_rounded = ((maxlen + 127) / 128) * 128;
    p.scale_softmax = scale;
    p.scale_softmax_log2 = scale * 1.4426950408889634f;
    p.cu_seqlens_q = p.cu_seqlens_k = cu;
    p.is_seqlens_k_cumulative = true;
    p.softmax_lse_ptr = lse;
    p.unpadded_lse = p.is_bf16 = p.is_causal = true;
    p.p_dropout = p.rp_dropout = 1.f;
    p.scale_softmax_rp_dropout = scale;
    p.window_size_left = maxlen;
    p.window_size_right = 0;
    p.blockmask = static_cast<int*>(bits);  // accessed as uint16_t [ceil(maxlen/64), T+128]
}

#define CHECK_CUDA(expr)                         \
    do {                                         \
        cudaError_t err = (expr);                \
        if (err != cudaSuccess) return int(err); \
    } while (0)
