#include "compression/gpu_codec.h"
#include "crc_checksum.h"
#include "frame.h"
#include "gpu_copy.h"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <nvcomp/crc32.h>
#include <nvcomp/deflate.h>

#include <memory>
#include <new>

namespace mooncake::compression {
namespace {
using Status = GpuDecodeStatus;

void Check(cudaError_t result) {
    if (result != cudaSuccess) throw Status::DecodeFailed;
}

void Check(nvcompStatus_t result) {
    if (result == nvcompErrorNotSupported) throw Status::Unavailable;
    if (result != nvcompSuccess) throw Status::DecodeFailed;
}

struct DeviceFree {
    void operator()(void* ptr) const { cudaFree(ptr); }
};

template <typename Type>
auto Allocate(size_t count) {
    void* ptr = nullptr;
    if (count) Check(cudaMalloc(&ptr, sizeof(Type) * count));
    return std::unique_ptr<Type, DeviceFree>(static_cast<Type*>(ptr));
}

template <typename Type>
struct Buffer {
    std::unique_ptr<Type, DeviceFree> storage;
    size_t capacity = 0;

    Type* Reserve(size_t count) {
        if (count > capacity) {
            storage = Allocate<Type>(count);
            capacity = count;
        }
        return storage.get();
    }
};

struct HostFree {
    void operator()(void* ptr) const { cudaFreeHost(ptr); }
};

template <typename Type>
struct Metadata : Buffer<Type> {
    std::unique_ptr<Type, HostFree> host;
    size_t host_capacity = 0;

    Type* Prepare(size_t count) {
        if (count > host_capacity) {
            void* ptr = nullptr;
            Check(cudaMallocHost(&ptr, count * sizeof(Type)));
            host.reset(static_cast<Type*>(ptr));
            host_capacity = count;
        }
        return this->Reserve(count);
    }

    Type* Upload(const Type* data, size_t count, cudaStream_t stream) {
        std::copy_n(data, count, host.get());
        auto ptr = this->storage.get();
        Check(cudaMemcpyAsync(ptr, host.get(), count * sizeof(Type),
                              cudaMemcpyHostToDevice, stream));
        return ptr;
    }

    void Download(size_t count, cudaStream_t stream) {
        Check(cudaMemcpyAsync(host.get(), this->storage.get(),
                              count * sizeof(Type), cudaMemcpyDeviceToHost,
                              stream));
    }
};

struct Stream {
    cudaStream_t handle = nullptr;
    cudaEvent_t done;
    Stream() { Check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming)); }
    cudaStream_t PrivateStream() {
        if (!handle)
            Check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking));
        return handle;
    }
    ~Stream() {
        cudaEventDestroy(done);
        if (handle) cudaStreamDestroy(handle);
    }
};

}  // namespace

struct GpuDecodeWorkspace::Impl {
    explicit Impl(int ordinal) : device(ordinal) {}
    int device;
    Stream owner;
    Buffer<char> scratch, compressed_data, aligned;
    Metadata<detail::ChunkCopy> copy_plan;
    Metadata<const void*> inputs, crc_input;
    Metadata<void*> outputs;
    Metadata<size_t> lengths, capacities, actual, crc_length;
    Metadata<nvcompStatus_t> statuses, crc_status;
    Metadata<uint32_t> crc;
    detail::Frame frame;
    std::vector<detail::ChunkCopy> copies;
    std::vector<size_t> sizes, limits;
    std::vector<void*> destinations;
    std::vector<const void*> sources;
    void Verify(const void* output, cudaStream_t stream);
    void Decode(std::string_view input, void* destination,
                nvcompAlignmentRequirements_t alignment, cudaStream_t stream);
};

GpuDecodeWorkspace::GpuDecodeWorkspace() = default;
GpuDecodeWorkspace::~GpuDecodeWorkspace() {
    if (pending_ && impl_) cudaEventSynchronize(impl_->owner.done);
}

void GpuDecodeWorkspace::Impl::Verify(const void* output, cudaStream_t stream) {
    auto src = crc_input.Upload(&output, 1, stream);
    auto bytes = crc_length.Upload(&frame.size, 1, stream);
    auto checksum_ptr = crc.storage.get();
    auto status = crc_status.storage.get();
    nvcompBatchedCRC32Opts_t opts{};
    opts.spec = nvcompCRC32;
    Check(nvcompBatchedCRC32GetHeuristicConf(nvcompCRC32IgnoredInputChunkBytes,
                                             1, &opts.kernel_conf, frame.size,
                                             stream));
    Check(nvcompBatchedCRC32Async(src, bytes, 1, checksum_ptr, opts,
                                  nvcompCRC32OnlySegment, status, stream));
    crc_status.Download(1, stream);
    crc.Download(1, stream);
}

GpuDecodeCapabilities ProbeGpuDecode() {
    GpuDecodeCapabilities caps;
    int ordinal;
    caps.device_query_error = cudaGetDevice(&ordinal);
    if (caps.device_query_error != cudaSuccess) {
        if (caps.device_query_error != cudaErrorNoDevice)
            caps.self_test = Status::DecodeFailed;
        return caps;
    }
    caps.device = ordinal;
#if CUDA_VERSION >= 13000
    CUdevice device;
    int mask;
    if (cuDeviceGet(&device, ordinal) == CUDA_SUCCESS &&
        cuDeviceGetAttribute(&mask,
                             CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_ALGORITHM_MASK,
                             device) == CUDA_SUCCESS)
        caps.hardware_deflate =
            (mask & CU_MEM_DECOMPRESS_ALGORITHM_DEFLATE) != 0;
#endif
    constexpr char sample[] =
        "MCKD\x01\x01\0\0\x10\0\0\0\x55\x4b\xbb\xec"
        "\x01\x05\0\0\0\x63\x60\x40\x05\0";
    try {
        auto output = Allocate<char>(16);
        caps.self_test = DecodeTrustedFrameToGpu({sample, sizeof(sample) - 1},
                                                 output.get(), 16);
    } catch (GpuDecodeStatus status) {
        caps.self_test = status;
    }
    return caps;
}

GpuDecodeStatus DecodeTrustedFrameToGpu(
    std::string_view input, void* destination, size_t capacity,
    std::optional<uint64_t> object_checksum) {
    GpuDecodeWorkspace workspace;
    return workspace.DecodeTrustedFrame(input, destination, capacity,
                                        object_checksum);
}

GpuDecodeStatus GpuDecodeWorkspace::DecodeTrustedFrame(
    std::string_view input, void* destination, size_t capacity,
    std::optional<uint64_t> object_checksum) {
    auto status = DecodeTrustedFrameAsync(input, destination, capacity, nullptr,
                                          object_checksum);
    return status == Status::Ok ? Wait() : status;
}

GpuDecodeStatus GpuDecodeWorkspace::DecodeTrustedFrameAsync(
    std::string_view input, void* destination, size_t capacity,
    cudaStream_t stream, std::optional<uint64_t> object_checksum) try {
    if (pending_) return Status::Busy;
    if (object_checksum &&
        ComputeCrcChecksum(input.data(), input.size()) != *object_checksum)
        return Status::FrameChecksumMismatch;
    detail::Frame initial;
    auto& frame = impl_ ? impl_->frame : initial;
    auto parsed =
        detail::ParseFrame(input, capacity, destination != nullptr, frame);
    if (parsed == detail::ParseStatus::Overflow) return Status::Overflow;
    if (parsed != detail::ParseStatus::Ok) return Status::InvalidArgument;
    if (!frame.size) {
        if (frame.checksum) return Status::ChecksumMismatch;
        pending_ = true;
        return Status::Ok;
    }

    int ordinal;
    if (cudaGetDevice(&ordinal) != cudaSuccess) return Status::Unavailable;
    if (impl_ && impl_->device != ordinal) return Status::InvalidArgument;
#if CUDART_VERSION >= 12080
    int stream_device;
    if (stream && (cudaStreamGetDevice(stream, &stream_device) != cudaSuccess ||
                   stream_device != ordinal))
        return Status::InvalidArgument;
#else
    if (stream && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
        CUcontext current, owner;
        if (cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
            cuStreamGetCtx(stream, &owner) != CUDA_SUCCESS || current != owner)
            return Status::InvalidArgument;
    }
#endif
    cudaPointerAttributes attrs{};
    if (cudaPointerGetAttributes(&attrs, destination) != cudaSuccess ||
        attrs.type != cudaMemoryTypeDevice || attrs.device != ordinal)
        return Status::InvalidArgument;
    auto opts = nvcompBatchedDeflateDecompressDefaultOpts;
    nvcompAlignmentRequirements_t alignment{};
    Check(
        nvcompBatchedDeflateDecompressGetRequiredAlignments(opts, &alignment));
    if (reinterpret_cast<uintptr_t>(destination) % alignment.output ||
        detail::kChunk % alignment.output)
        return Status::InvalidArgument;

    if (!impl_) {
        impl_ = std::make_unique<Impl>(ordinal);
        impl_->frame = std::move(initial);
    }
    if (!stream) stream = impl_->owner.PrivateStream();
    impl_->Decode(input, destination, alignment, stream);
    pending_ = true;
    return Status::Ok;
} catch (GpuDecodeStatus status) {
    return status;
} catch (const std::bad_alloc&) {
    return Status::DecodeFailed;
}

GpuDecodeStatus GpuDecodeWorkspace::Wait() try {
    if (!pending_) return Status::InvalidArgument;
    if (!impl_ || !impl_->frame.size) {
        pending_ = false;
        return Status::Ok;
    }
    int ordinal;
    Check(cudaGetDevice(&ordinal));
    if (impl_->device != ordinal) return Status::InvalidArgument;
    auto result = cudaEventSynchronize(impl_->owner.done);
    pending_ = false;
    Check(result);
    for (size_t index = 0; index < impl_->limits.size(); ++index) {
        Check(impl_->statuses.host.get()[index]);
        if (impl_->actual.host.get()[index] != impl_->limits[index])
            return Status::DecodeFailed;
    }
    Check(*impl_->crc_status.host);
    return *impl_->crc.host == impl_->frame.checksum ? Status::Ok
                                                     : Status::ChecksumMismatch;
} catch (GpuDecodeStatus status) {
    return status;
}

void GpuDecodeWorkspace::Impl::Decode(std::string_view input, void* destination,
                                      nvcompAlignmentRequirements_t alignment,
                                      cudaStream_t stream) {
    auto output = static_cast<char*>(destination);
    copies.clear();
    sizes.clear();
    limits.clear();
    destinations.clear();
    sources.clear();
    auto encoded = compressed_data.Reserve(input.size());
    size_t offset = input.size() - frame.payload.size();
    size_t required = 0;
    for (auto [compressed, stored] : frame.table) {
        if (compressed && offset % alignment.input)
            required += (stored + alignment.input - 1) / alignment.input *
                        alignment.input;
        offset += stored;
    }
    auto next = aligned.Reserve(required);
    offset = input.size() - frame.payload.size();
    for (size_t index = 0; index < frame.table.size(); ++index) {
        auto [compressed, stored] = frame.table[index];
        const size_t base = index * detail::kChunk;
        auto data = encoded + offset;
        if (compressed) {
            if (offset % alignment.input) {
                copies.push_back({data, next, stored});
                data = next;
                next += (stored + alignment.input - 1) / alignment.input *
                        alignment.input;
            }
            sources.push_back(data);
            sizes.push_back(stored);
            limits.push_back(std::min(detail::kChunk, frame.size - base));
            destinations.push_back(output + base);
        } else {
            copies.push_back({data, output + base, stored});
        }
        offset += stored;
    }
    const auto count = sources.size();
    auto opts = nvcompBatchedDeflateDecompressDefaultOpts;
    size_t needed = 0;
    if (count) {
        Check(nvcompBatchedDeflateDecompressGetTempSize(
            count, detail::kChunk, opts, &needed, frame.size, stream));
    }
    auto temp = scratch.Reserve(needed);
    copy_plan.Prepare(copies.size());
    inputs.Prepare(count);
    outputs.Prepare(count);
    lengths.Prepare(count);
    capacities.Prepare(count);
    auto decoded = actual.Prepare(count);
    auto status = statuses.Prepare(count);
    crc_input.Prepare(1);
    crc_length.Prepare(1);
    crc.Prepare(1);
    crc_status.Prepare(1);

    Check(cudaMemcpyAsync(encoded, input.data(), input.size(),
                          cudaMemcpyHostToDevice, stream));
    try {
        if (!copies.empty()) {
            auto plan = copy_plan.Upload(copies.data(), copies.size(), stream);
            Check(detail::CopyChunks(plan, copies.size(), stream));
        }
        if (count) {
            auto src = inputs.Upload(sources.data(), count, stream);
            auto dst = outputs.Upload(destinations.data(), count, stream);
            auto stored_bytes = lengths.Upload(sizes.data(), count, stream);
            auto logical_bytes =
                capacities.Upload(limits.data(), count, stream);
            Check(nvcompBatchedDeflateDecompressAsync(
                src, stored_bytes, logical_bytes, decoded, count, temp, needed,
                dst, opts, status, stream));
            statuses.Download(count, stream);
            actual.Download(count, stream);
        }
        Verify(destination, stream);
        Check(cudaEventRecord(owner.done, stream));
    } catch (...) {
        cudaStreamSynchronize(stream);
        throw;
    }
}
}  // namespace mooncake::compression
