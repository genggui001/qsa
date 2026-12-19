#include "attention/dsa/topk/persistent_topk.cuh"

extern "C" int qsa_filter(const float* scores, int* indices, const int* lengths,
                          int rows, int width, cudaStream_t stream) {
    return int(vllm::FilteredTopKRaggedTransform<float, int32_t, 512>(
        scores, indices, lengths, rows, 512, width, stream));
}

extern "C" const char* qsa_error(int error) {
    return cudaGetErrorString(static_cast<cudaError_t>(error));
}

// Write one document-local bit per group of four keys. The final incomplete
// group is always selected. Callers provide IDs in packed query order.
__global__ void pack_kernel(const int* ids, const int* positions, unsigned short* bits,
                            int tokens, int tiles) {
    extern __shared__ unsigned int buffer[];
    const int row = blockIdx.x;
    const int n = positions[row];
    for (int i = threadIdx.x; i < (tiles + 1) / 2; i += blockDim.x) buffer[i] = 0;
    __syncthreads();
    for (int j = threadIdx.x; j < min(n / 4, 512); j += blockDim.x) {
        const unsigned int col = ids[row * 512 + j];
        if (col < unsigned(n / 4)) atomicOr(buffer + col / 32, 1u << (col % 32));
    }
    if (!threadIdx.x && n % 4) atomicOr(buffer + n / 128, 1u << ((n / 4) % 32));
    __syncthreads();
    for (int i = threadIdx.x; i < tiles; i += blockDim.x) {
        bits[size_t(i) * (tokens + 128) + row] = buffer[i / 2] >> ((i % 2) * 16);
    }
}

extern "C" int qsa_pack_rows(const int* ids, const int* positions, unsigned short* bits,
                             int tokens, int tiles, cudaStream_t stream) {
    pack_kernel<<<tokens, 128, 4 * ((tiles + 1) / 2), stream>>>(ids, positions, bits, tokens, tiles);
    return cudaGetLastError();
}
