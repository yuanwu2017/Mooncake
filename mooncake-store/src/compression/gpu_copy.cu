#include "gpu_copy.h"

namespace mooncake::compression::detail {
namespace {
__global__ void CopyChunksKernel(const ChunkCopy* copies) {
    const auto copy = copies[blockIdx.x];
    for (size_t offset = threadIdx.x; offset < copy.size; offset += blockDim.x)
        copy.destination[offset] = copy.source[offset];
}
}  // namespace

cudaError_t CopyChunks(const ChunkCopy* copies, size_t count,
                       cudaStream_t stream) {
    void* args[] = {&copies};
    return cudaLaunchKernel(CopyChunksKernel,
                            dim3(static_cast<unsigned>(count)), dim3(256), args,
                            0, stream);
}
}  // namespace mooncake::compression::detail
