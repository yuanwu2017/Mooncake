#pragma once

#include <cuda_runtime_api.h>

namespace mooncake::compression::detail {
struct ChunkCopy {
    const char* source;
    char* destination;
    size_t size;
};

cudaError_t CopyChunks(const ChunkCopy* copies, size_t count,
                       cudaStream_t stream);
}  // namespace mooncake::compression::detail
