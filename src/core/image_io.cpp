#include "yolo/image_io.hpp"

#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_PNM
#define STBI_FAILURE_USERMSG
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../third_party/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_WRITE_STATIC
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#include "../third_party/stb_image_write.h"
#pragma GCC diagnostic pop

namespace yolo
{

Result<Image> load_image(const std::string& path) {
    int width = 0;
    int height = 0;
    int source_channels = 0;
    const std::unique_ptr<stbi_uc, void (*)(void*)> decoded{
        stbi_load(path.c_str(), &width, &height, &source_channels, 3),
        stbi_image_free};
    if (!decoded) {
        return {.error = make_error(
                    ErrorCode::io_error,
                    "Could not read image '" + path +
                        "': " + stbi_failure_reason() +
                        ". Supported formats: JPEG, PNG, BMP, PPM.",
                    ErrorContext{.component = std::string{"image_io"}})};
    }

    Image image{};
    image.size = {width, height};
    image.pixels.resize(static_cast<std::size_t>(width) * height * 3);
    std::memcpy(image.pixels.data(), decoded.get(), image.pixels.size());
    return {.value = std::move(image), .error = {}};
}

Error save_image(const Image& image, const std::string& path) {
    const int width = image.size.width;
    const int height = image.size.height;
    const bool bgr = image.format == PixelFormat::bgr8;
    if ((!bgr && image.format != PixelFormat::rgb8) || image.size.empty() ||
        image.pixels.size() < static_cast<std::size_t>(width) * height * 3) {
        return make_error(ErrorCode::invalid_argument,
                          "save_image() needs a non-empty rgb8 or bgr8 image.",
                          ErrorContext{.component = std::string{"image_io"}});
    }

    // The encoders take RGB.
    std::vector<std::byte> rgb{};
    const std::byte* pixels = image.pixels.data();
    if (bgr) {
        rgb = image.pixels;
        for (std::size_t i = 0; i + 2 < rgb.size(); i += 3) {
            std::swap(rgb[i], rgb[i + 2]);
        }
        pixels = rgb.data();
    }

    const int written =
        path.ends_with(".png") || path.ends_with(".PNG")
            ? stbi_write_png(path.c_str(), width, height, 3, pixels, width * 3)
            : stbi_write_jpg(path.c_str(), width, height, 3, pixels, 92);
    if (written == 0) {
        return make_error(ErrorCode::io_error,
                          "Could not write image '" + path + "'.",
                          ErrorContext{.component = std::string{"image_io"}});
    }

    return {};
}

}  // namespace yolo
