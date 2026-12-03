#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "yolo/core/error.hpp"
#include "yolo/core/image.hpp"

namespace yolo
{

// An image that owns its pixels. `view()` is valid while the image lives.
struct Image
{
    std::vector<std::byte> pixels{};
    Size2i size{};
    PixelFormat format{PixelFormat::rgb8};

    [[nodiscard]] ImageView view() const noexcept {
        return ImageView{
            .bytes = pixels,
            .size = size,
            .stride_bytes =
                static_cast<std::ptrdiff_t>(size.width) * channel_count(format),
            .format = format,
        };
    }
};

// Decode a JPEG, PNG, BMP or PPM file into an RGB image.
[[nodiscard]] Result<Image> load_image(const std::string& path);

// Write an `rgb8` or `bgr8` image: a PNG for a `.png` path, a JPEG otherwise.
Error save_image(const Image& image, const std::string& path);

}  // namespace yolo
