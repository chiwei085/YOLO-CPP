#include "yolo/detail/image_resize.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace yolo::detail
{
namespace
{

// OpenCV's fixed-point interpolation weights: 11 fractional bits.
constexpr float kCoefficientScale = 2048.0F;

struct Axis
{
    std::vector<int> first{};   // source index of the first tap
    std::vector<int> second{};  // source index of the second tap
    std::vector<int> weight_first{};
    std::vector<int> weight_second{};
};

// The taps and weights cv::resize computes for one axis. Along x it clamps
// the position before weighting; along y it weights first and clamps only the
// row indices, which matters on the first and last rows when upscaling.
Axis make_axis(int target, int source, bool clamp_position) {
    Axis axis{};
    axis.first.resize(static_cast<std::size_t>(target));
    axis.second.resize(static_cast<std::size_t>(target));
    axis.weight_first.resize(static_cast<std::size_t>(target));
    axis.weight_second.resize(static_cast<std::size_t>(target));

    const double scale = 1.0 / (static_cast<double>(target) / source);
    for (int i = 0; i < target; ++i) {
        float fraction = static_cast<float>((i + 0.5) * scale - 0.5);
        int index = static_cast<int>(std::floor(fraction));
        fraction -= static_cast<float>(index);
        if (clamp_position) {
            if (index < 0) {
                fraction = 0.0F;
                index = 0;
            }
            if (index >= source - 1) {
                fraction = 0.0F;
                index = source - 1;
            }
        }

        const auto at = static_cast<std::size_t>(i);
        axis.first[at] = std::clamp(index, 0, source - 1);
        axis.second[at] = std::clamp(index + 1, 0, source - 1);
        axis.weight_first[at] = static_cast<int>(
            std::lrintf((1.0F - fraction) * kCoefficientScale));
        axis.weight_second[at] =
            static_cast<int>(std::lrintf(fraction * kCoefficientScale));
    }

    return axis;
}

void halve_by_area(const std::uint8_t* source, std::ptrdiff_t source_stride,
                   int channels, std::uint8_t* target, Size2i target_size,
                   std::ptrdiff_t target_stride) {
    const int row_values = target_size.width * channels;
    for (int y = 0; y < target_size.height; ++y) {
        const std::uint8_t* top = source + (2 * y) * source_stride;
        const std::uint8_t* bottom = top + source_stride;
        std::uint8_t* out = target + y * target_stride;
        for (int i = 0; i < row_values; ++i) {
            const int at = (i / channels) * 2 * channels + i % channels;
            out[i] = static_cast<std::uint8_t>((top[at] + top[at + channels] +
                                                bottom[at] +
                                                bottom[at + channels] + 2) >>
                                               2);
        }
    }
}

}  // namespace

std::array<int, 4> source_channel_map(
    PixelFormat source_format, ColorConversion color_conversion) noexcept {
    // Output channels in canonical BGRA order, then swapped to RGBA if asked.
    std::array<int, 4> bgra{0, 1, 2, 3};
    switch (source_format) {
        case PixelFormat::gray8:
            bgra = {0, 0, 0, -1};
            break;
        case PixelFormat::bgr8:
            bgra = {0, 1, 2, -1};
            break;
        case PixelFormat::rgb8:
            bgra = {2, 1, 0, -1};
            break;
        case PixelFormat::bgra8:
            break;
        case PixelFormat::rgba8:
            bgra = {2, 1, 0, 3};
            break;
    }

    if (color_conversion == ColorConversion::swap_rb) {
        std::swap(bgra[0], bgra[2]);
    }

    return bgra;
}

void resize_bilinear_u8(const std::uint8_t* source, Size2i source_size,
                        std::ptrdiff_t source_stride, int channels,
                        std::uint8_t* target, Size2i target_size,
                        std::ptrdiff_t target_stride) {
    const int row_values = target_size.width * channels;
    if (source_size.width == target_size.width &&
        source_size.height == target_size.height) {
        for (int y = 0; y < target_size.height; ++y) {
            std::memcpy(target + y * target_stride, source + y * source_stride,
                        static_cast<std::size_t>(row_values));
        }
        return;
    }

    if (source_size.width == 2 * target_size.width &&
        source_size.height == 2 * target_size.height) {
        halve_by_area(source, source_stride, channels, target, target_size,
                      target_stride);
        return;
    }

    const Axis x_axis = make_axis(target_size.width, source_size.width, true);
    const Axis y_axis =
        make_axis(target_size.height, source_size.height, false);

    // Horizontally interpolated source rows, kept for the next target row.
    std::vector<int> buffer_a(static_cast<std::size_t>(row_values));
    std::vector<int> buffer_b(static_cast<std::size_t>(row_values));
    int* rows[2] = {buffer_a.data(), buffer_b.data()};
    int cached[2] = {-1, -1};

    const auto interpolate_row = [&](int source_row, int* out) {
        const std::uint8_t* in = source + source_row * source_stride;
        for (int x = 0; x < target_size.width; ++x) {
            const auto at = static_cast<std::size_t>(x);
            const std::uint8_t* first = in + x_axis.first[at] * channels;
            const std::uint8_t* second = in + x_axis.second[at] * channels;
            const int weight_first = x_axis.weight_first[at];
            const int weight_second = x_axis.weight_second[at];
            for (int c = 0; c < channels; ++c) {
                out[x * channels + c] =
                    first[c] * weight_first + second[c] * weight_second;
            }
        }
    };

    for (int y = 0; y < target_size.height; ++y) {
        const auto at = static_cast<std::size_t>(y);
        const int first_row = y_axis.first[at];
        const int second_row = y_axis.second[at];

        if (cached[0] != first_row) {
            if (cached[1] == first_row) {
                std::swap(rows[0], rows[1]);
                std::swap(cached[0], cached[1]);
            }
            else {
                interpolate_row(first_row, rows[0]);
                cached[0] = first_row;
            }
        }
        if (second_row != first_row && cached[1] != second_row) {
            interpolate_row(second_row, rows[1]);
            cached[1] = second_row;
        }

        const int* top = rows[0];
        const int* bottom = second_row == first_row ? rows[0] : rows[1];
        const int weight_top = y_axis.weight_first[at];
        const int weight_bottom = y_axis.weight_second[at];
        std::uint8_t* out = target + y * target_stride;
        for (int i = 0; i < row_values; ++i) {
            out[i] = static_cast<std::uint8_t>(
                (((weight_top * (top[i] >> 4)) >> 16) +
                 ((weight_bottom * (bottom[i] >> 4)) >> 16) + 2) >>
                2);
        }
    }
}

}  // namespace yolo::detail
