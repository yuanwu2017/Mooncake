#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>

struct CUstream_st;

namespace mooncake::compression {

enum class GpuDecodeStatus {
    Ok,
    InvalidArgument,
    Overflow,
    Unavailable,
    DecodeFailed,
    ChecksumMismatch,
    FrameChecksumMismatch,
    Busy
};

struct GpuDecodeCapabilities {
    int device = -1;
    std::optional<bool> hardware_deflate;
    GpuDecodeStatus self_test = GpuDecodeStatus::Unavailable;
    int device_query_error = 0;
};

[[nodiscard]] GpuDecodeCapabilities ProbeGpuDecode();

class GpuDecodeWorkspace {
   public:
    GpuDecodeWorkspace();
    ~GpuDecodeWorkspace();
    GpuDecodeWorkspace(const GpuDecodeWorkspace&) = delete;
    GpuDecodeWorkspace& operator=(const GpuDecodeWorkspace&) = delete;

    [[nodiscard]] GpuDecodeStatus DecodeTrustedFrame(
        std::string_view frame, void* destination, size_t capacity,
        std::optional<uint64_t> object_checksum = std::nullopt);

    [[nodiscard]] GpuDecodeStatus DecodeTrustedFrameAsync(
        std::string_view frame, void* destination, size_t capacity,
        CUstream_st* stream,
        std::optional<uint64_t> object_checksum = std::nullopt);
    [[nodiscard]] GpuDecodeStatus Wait();

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool pending_ = false;
};

[[nodiscard]] GpuDecodeStatus DecodeTrustedFrameToGpu(
    std::string_view frame, void* destination, size_t capacity,
    std::optional<uint64_t> object_checksum = std::nullopt);

}  // namespace mooncake::compression
