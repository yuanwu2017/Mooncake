#pragma once

#include <algorithm>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

namespace mooncake::compression::detail {
constexpr size_t kChunk = 32768;
constexpr std::string_view kMagic = "MCKD";
constexpr uint8_t kVersion = 1;
constexpr uint8_t kCodecRawDeflate = 1;
constexpr uint8_t kChunkRaw = 0;
constexpr uint8_t kChunkDeflate = 1;
constexpr size_t kHeader = 16;
constexpr size_t kChunkEntry = 5;

struct Frame {
    size_t size;
    uint32_t checksum;
    std::vector<std::pair<bool, size_t>> table;
    std::string_view payload;
};

enum class ParseStatus { Ok, Invalid, Overflow };

inline ParseStatus ParseFrame(std::string_view input, size_t capacity,
                              bool has_destination, Frame& result) {
    if (input.size() < kHeader || !input.starts_with(kMagic))
        return ParseStatus::Invalid;
    input.remove_prefix(kMagic.size());
    if (input[0] != kVersion || input[1] != kCodecRawDeflate || input[2] ||
        input[3])
        return ParseStatus::Invalid;
    input.remove_prefix(4);
    auto read32 = [&] {
        uint32_t value = 0;
        for (unsigned shift = 0; shift < 32; shift += 8)
            value |= uint32_t(static_cast<unsigned char>(input[shift / 8]))
                     << shift;
        input.remove_prefix(4);
        return value;
    };
    const size_t size = read32();
    if (!has_destination && (size || capacity)) return ParseStatus::Invalid;
    const auto checksum = read32();
    if (size > capacity) return ParseStatus::Overflow;
    const size_t chunks = (size + kChunk - 1) / kChunk;
    if (input.size() / kChunkEntry < chunks) return ParseStatus::Invalid;
    result.table.resize(chunks);
    size_t payload = 0;
    for (size_t index = 0; index < chunks; ++index) {
        const auto kind = static_cast<uint8_t>(input[0]);
        input.remove_prefix(1);
        const size_t stored = read32();
        const size_t logical = std::min(kChunk, size - index * kChunk);
        if ((kind == kChunkRaw && stored != logical) ||
            (kind == kChunkDeflate && (stored == 0 || stored >= logical)) ||
            kind > kChunkDeflate)
            return ParseStatus::Invalid;
        result.table[index] = {kind == kChunkDeflate, stored};
        payload += stored;
    }
    if (payload != input.size()) return ParseStatus::Invalid;
    result.size = size;
    result.checksum = checksum;
    result.payload = input;
    return ParseStatus::Ok;
}
}  // namespace mooncake::compression::detail
