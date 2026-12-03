#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "yolo/core/image.hpp"

namespace yolo::detail
{

// An owned 8-bit image, pixels interleaved (HWC).
struct ByteImage
{
    Size2i size{};
    int channels{0};
    std::vector<std::uint8_t> pixels{};
};

// For each output channel, the byte of a source pixel it is read from, or -1
// where the source has no such channel (alpha of a three-channel image). Not
// meaningful for a gray output, which mixes channels.
[[nodiscard]] std::array<int, 4> source_channel_map(
    PixelFormat source_format, ColorConversion color_conversion) noexcept;

// Bilinear resize of an interleaved 8-bit image. The result equals
// cv2.resize(..., interpolation=cv2.INTER_LINEAR) bit for bit, including its
// 2x2 averaging when both sides are exactly halved, so preprocessing matches
// what Ultralytics feeds a model.
void resize_bilinear_u8(const std::uint8_t* source, Size2i source_size,
                        std::ptrdiff_t source_stride, int channels,
                        std::uint8_t* target, Size2i target_size,
                        std::ptrdiff_t target_stride);

}  // namespace yolo::detail
