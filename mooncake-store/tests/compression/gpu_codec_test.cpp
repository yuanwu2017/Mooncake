#include "compression/block_codec.h"
#include "compression/gpu_codec.h"
#include "crc_checksum.h"

#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>

using mooncake::compression::DecodeTrustedFrameToGpu;
using mooncake::compression::ProbeGpuDecode;
using Status = mooncake::compression::GpuDecodeStatus;

namespace {
void Require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void CheckForeignStream(int device) {
    int count;
    Require(cudaGetDeviceCount(&count) == cudaSuccess, "device count");
    if (count < 2) return;
    const int other = (device + 1) % count;
    cudaStream_t stream;
    Require(cudaSetDevice(other) == cudaSuccess &&
                cudaStreamCreate(&stream) == cudaSuccess &&
                cudaSetDevice(device) == cudaSuccess,
            "foreign stream setup");
    auto frame = mooncake::compression::Encode(
        "end", mooncake::compression::Backend::Cpu);
    void* output = nullptr;
    Require(frame.has_value() && cudaMalloc(&output, 3) == cudaSuccess,
            "device output");
    mooncake::compression::GpuDecodeWorkspace workspace;
    Require(workspace.DecodeTrustedFrameAsync(*frame, output, 3, stream) ==
                Status::InvalidArgument,
            "foreign stream");
    Require(workspace.DecodeTrustedFrame(*frame, output, 3) == Status::Ok,
            "retry after foreign stream");
    Require(cudaFree(output) == cudaSuccess &&
                cudaSetDevice(other) == cudaSuccess &&
                cudaStreamDestroy(stream) == cudaSuccess &&
                cudaSetDevice(device) == cudaSuccess,
            "foreign stream cleanup");
}

void CheckFrame(mooncake::compression::GpuDecodeWorkspace& workspace,
                bool mixed) {
    std::string raw;
    if (mixed) raw = std::string(32768, 'a') + std::string(32768, 'b');
    raw += "end";
    auto encoded =
        mooncake::compression::Encode(raw, mooncake::compression::Backend::Cpu);
    Require(encoded.has_value(), "CPU encode");
    auto& frame = *encoded;
    const size_t payload = mixed ? 31 : 21;
    Require(frame.size() > payload && frame[payload - 5] == 0 &&
                (!mixed || (frame[16] == 1 && frame[21] == 1)),
            "expected MCKD layout");
    const auto encoded_crc =
        mooncake::ComputeCrcChecksum(frame.data(), frame.size());
    void* output = nullptr;
    Require(cudaMalloc(&output, raw.size()) == cudaSuccess, "allocate");
    Require(cudaMemset(output, 'x', raw.size()) == cudaSuccess, "poison");
    frame[payload] ^= 1;
    Require(
        workspace.DecodeTrustedFrame(frame, output, raw.size(), encoded_crc) ==
            Status::FrameChecksumMismatch,
        "encoded payload checksum");
    std::string observed(raw.size(), 0);
    Require(cudaMemcpy(observed.data(), output, raw.size(),
                       cudaMemcpyDeviceToHost) == cudaSuccess &&
                observed == std::string(raw.size(), 'x'),
            "checksum failure modified destination");
    frame[payload] ^= 1;
    auto decode = [&](size_t size) {
        return workspace.DecodeTrustedFrame(frame, output, size);
    };
    Require(decode(raw.size() - 1) == Status::Overflow, "short buffer");
    Require(DecodeTrustedFrameToGpu(frame, output, raw.size(),
                                    encoded_crc ^ (uint64_t{1} << 63)) ==
                Status::FrameChecksumMismatch,
            "full width object checksum");
    Require(DecodeTrustedFrameToGpu(frame, raw.data(), raw.size()) ==
                Status::InvalidArgument,
            "host destination");
    Require(workspace.DecodeTrustedFrame(frame, output, raw.size(),
                                         encoded_crc) == Status::Ok,
            "decode");
    Require(cudaMemcpy(observed.data(), output, raw.size(),
                       cudaMemcpyDeviceToHost) == cudaSuccess &&
                observed == raw,
            "bytes");
    cudaStream_t stream;
    cudaEvent_t ready;
    void* pinned = nullptr;
    Require(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
                    cudaSuccess &&
                cudaEventCreateWithFlags(&ready, cudaEventDisableTiming) ==
                    cudaSuccess &&
                cudaMallocHost(&pinned, frame.size()) == cudaSuccess,
            "async resources");
    frame.copy(static_cast<char*>(pinned), frame.size());
    std::string_view source(static_cast<char*>(pinned), frame.size());
    Require(cudaMemsetAsync(output, 'x', raw.size(), stream) == cudaSuccess,
            "stream poison");
    Require(workspace.DecodeTrustedFrameAsync(
                source, output, raw.size(), stream, encoded_crc) == Status::Ok,
            "async submit");
    Require(decode(raw.size()) == Status::Busy, "overlap");
    Require(cudaEventRecord(ready, stream) == cudaSuccess &&
                cudaStreamWaitEvent(nullptr, ready, 0) == cudaSuccess &&
                cudaMemcpy(observed.data(), output, raw.size(),
                           cudaMemcpyDeviceToHost) == cudaSuccess &&
                observed == raw,
            "caller stream ordering");
    Require(workspace.Wait() == Status::Ok, "async validation");
    Require(workspace.Wait() == Status::InvalidArgument, "double wait");
    Require(cudaMemsetAsync(output, 'x', raw.size(), stream) == cudaSuccess,
            "poison before destruction");
    {
        mooncake::compression::GpuDecodeWorkspace pending;
        cudaDeviceProp properties{};
        Require(cudaGetDeviceProperties(&properties, -1) ==
                        cudaErrorInvalidDevice &&
                    cudaPeekAtLastError() == cudaErrorInvalidDevice,
                "seed prior CUDA error");
        Require(pending.DecodeTrustedFrameAsync(source, output, raw.size(),
                                                stream) == Status::Ok,
                "submit with prior CUDA error");
        (void)cudaGetLastError();
    }
    Require(cudaStreamQuery(stream) == cudaSuccess &&
                cudaMemcpy(observed.data(), output, raw.size(),
                           cudaMemcpyDeviceToHost) == cudaSuccess &&
                observed == raw,
            "destruction drains pending work");
    static_cast<char*>(pinned)[12] ^= 1;
    Require(workspace.DecodeTrustedFrameAsync(source, output, raw.size(),
                                              stream) == Status::Ok &&
                workspace.Wait() == Status::ChecksumMismatch,
            "async checksum");
    cudaFreeHost(pinned);
    cudaEventDestroy(ready);
    cudaStreamDestroy(stream);
    frame[12] ^= 1;
    Require(decode(raw.size()) == Status::ChecksumMismatch, "checksum");
    frame.pop_back();
    Require(decode(raw.size()) == Status::InvalidArgument, "truncated");
    cudaFree(output);
}
}  // namespace

int main() {
    Require(DecodeTrustedFrameToGpu({}, nullptr, 0) == Status::InvalidArgument,
            "empty input");
    mooncake::compression::GpuDecodeWorkspace workspace;
    std::string empty("MCKD\x01\x01", 6);
    empty.resize(16);
    Require(workspace.DecodeTrustedFrameAsync(empty, nullptr, 0, nullptr) ==
                    Status::Ok &&
                workspace.Wait() == Status::Ok,
            "empty frame");
    auto caps = ProbeGpuDecode();
    if (caps.device_query_error == cudaErrorNoDevice) return 77;
    Require(
        caps.device_query_error == cudaSuccess,
        cudaGetErrorString(static_cast<cudaError_t>(caps.device_query_error)));
    Require(caps.self_test == Status::Ok, "GPU self-test");
    CheckForeignStream(caps.device);
    CheckFrame(workspace, false);
    CheckFrame(workspace, true);
    CheckFrame(workspace, false);
    CheckFrame(workspace, true);
}
