#include "yolo/detail/classification_resize.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace yolo::detail
{
namespace
{

// Pillow's resampling precision: 8-bit pixels, 22 fractional bits.
constexpr std::uint32_t precision_bits = 32U - 8U - 2U;
constexpr std::int32_t rounding = 1 << (precision_bits - 1U);

double bilinear_filter(double x) {
    if (x < 0.0) {
        x = -x;
    }
    return x < 1.0 ? 1.0 - x : 0.0;
}

std::uint8_t clip8(std::int32_t value) {
    const std::int32_t shifted = value >> precision_bits;
    if (shifted < 0) {
        return 0;
    }
    if (shifted > 255) {
        return 255;
    }
    return static_cast<std::uint8_t>(shifted);
}

struct CoeffTable
{
    int kernel_size{0};
    std::vector<int32_t> bounds{};
    std::vector<std::int32_t> weights{};
};

CoeffTable precompute_coeffs(int input_size, int output_size) {
    const double in0 = 0.0;
    const double in1 = static_cast<double>(input_size);
    const double scale = (in1 - in0) / static_cast<double>(output_size);
    double filter_scale = scale;
    if (filter_scale < 1.0) {
        filter_scale = 1.0;
    }

    const double support = 1.0 * filter_scale;
    const int kernel_size = static_cast<int>(std::ceil(support)) * 2 + 1;

    std::vector<int32_t> bounds(static_cast<std::size_t>(output_size) * 2U);
    std::vector<double> coeffs(static_cast<std::size_t>(output_size * kernel_size));

    constexpr double half_pixel = 0.5;
    for (int out_index = 0; out_index < output_size; ++out_index) {
        const double center = in0 + (static_cast<double>(out_index) + half_pixel) * scale;
        const double sample_scale = 1.0 / filter_scale;

        int xmin = static_cast<int>(center - support + half_pixel);
        xmin = std::max(xmin, 0);
        int xmax = static_cast<int>(center + support + half_pixel);
        xmax = std::min(xmax, input_size);
        const int count = xmax - xmin;

        double sum = 0.0;
        double* kernel = coeffs.data() + static_cast<std::size_t>(out_index * kernel_size);
        int k = 0;
        for (; k < count; ++k) {
            const double weight =
                bilinear_filter((static_cast<double>(k + xmin) - center + half_pixel) *
                                sample_scale);
            kernel[k] = weight;
            sum += weight;
        }
        for (int i = 0; i < count; ++i) {
            if (sum != 0.0) {
                kernel[i] /= sum;
            }
        }
        for (; k < kernel_size; ++k) {
            kernel[k] = 0.0;
        }
        bounds[static_cast<std::size_t>(out_index) * 2U] = xmin;
        bounds[static_cast<std::size_t>(out_index) * 2U + 1U] = count;
    }

    std::vector<std::int32_t> quantized(coeffs.size());
    const double scale_shift = static_cast<double>(1U << precision_bits);
    for (std::size_t i = 0; i < coeffs.size(); ++i) {
        const double coeff = coeffs[i];
        quantized[i] = static_cast<std::int32_t>(
            coeff < 0.0 ? std::trunc(-0.5 + coeff * scale_shift)
                        : std::trunc(0.5 + coeff * scale_shift));
    }

    return CoeffTable{
        .kernel_size = kernel_size,
        .bounds = std::move(bounds),
        .weights = std::move(quantized),
    };
}

// The source as 8-bit gray, weighted as the float pipeline weighted it.
std::vector<std::uint8_t> to_gray(const ImageView& image) {
    const std::array<int, 4> bgr =
        source_channel_map(image.format, ColorConversion::none);
    const int channels = image.channels();
    std::vector<std::uint8_t> gray(static_cast<std::size_t>(image.size.width) *
                                   static_cast<std::size_t>(image.size.height));
    for (int y = 0; y < image.size.height; ++y) {
        const auto* row = reinterpret_cast<const std::uint8_t*>(
            image.bytes.data() + y * image.stride_bytes);
        std::uint8_t* out =
            gray.data() + static_cast<std::size_t>(y) * image.size.width;
        for (int x = 0; x < image.size.width; ++x) {
            const std::uint8_t* pixel = row + x * channels;
            const float value = 0.114F * static_cast<float>(pixel[bgr[0]]) +
                                0.587F * static_cast<float>(pixel[bgr[1]]) +
                                0.299F * static_cast<float>(pixel[bgr[2]]);
            out[x] = static_cast<std::uint8_t>(
                std::clamp(std::lround(value), 0L, 255L));
        }
    }

    return gray;
}

}  // namespace

ByteImage resize_classification_region(const ImageView& image,
                                       const PreprocessPolicy& policy,
                                       Size2i resized_size, RectI region) {
    // The source as the horizontal pass reads it: gray is mixed up front,
    // every other format is read in place through a channel map.
    std::vector<std::uint8_t> gray{};
    const auto* source =
        reinterpret_cast<const std::uint8_t*>(image.bytes.data());
    std::ptrdiff_t source_stride = image.stride_bytes;
    int source_channels = image.channels();
    std::array<int, 4> channel_map =
        source_channel_map(image.format, policy.color_conversion);
    const int channels = channel_count(policy.output_format);
    if (policy.output_format == PixelFormat::gray8) {
        gray = to_gray(image);
        source = gray.data();
        source_stride = image.size.width;
        source_channels = 1;
        channel_map = {0, -1, -1, -1};
    }

    const CoeffTable x_coeffs =
        precompute_coeffs(image.size.width, resized_size.width);
    const CoeffTable y_coeffs =
        precompute_coeffs(image.size.height, resized_size.height);

    // Only the source rows the region's rows read, and only its columns.
    const auto y_bound = [&](int y, std::size_t part) {
        return y_coeffs.bounds[static_cast<std::size_t>(y) * 2U + part];
    };
    const int row_begin = y_bound(region.y, 0);
    const int last = region.y + region.height - 1;
    const int row_end = y_bound(last, 0) + y_bound(last, 1);
    const int row_count = row_end - row_begin;
    const std::size_t row_values =
        static_cast<std::size_t>(region.width) * channels;

    std::vector<std::uint8_t> horizontal(static_cast<std::size_t>(row_count) *
                                         row_values);
    for (int row = 0; row < row_count; ++row) {
        const std::uint8_t* in = source + (row_begin + row) * source_stride;
        std::uint8_t* out =
            horizontal.data() + static_cast<std::size_t>(row) * row_values;
        for (int x = 0; x < region.width; ++x) {
            const auto column = static_cast<std::size_t>(region.x + x);
            const int xmin = x_coeffs.bounds[column * 2U];
            const int count = x_coeffs.bounds[column * 2U + 1U];
            const std::int32_t* weights =
                x_coeffs.weights.data() + column * x_coeffs.kernel_size;
            for (int c = 0; c < channels; ++c) {
                const int offset = channel_map[static_cast<std::size_t>(c)];
                if (offset < 0) {
                    out[x * channels + c] = 0;
                    continue;
                }

                std::int32_t accum = rounding;
                const std::uint8_t* tap = in + xmin * source_channels + offset;
                for (int k = 0; k < count; ++k) {
                    accum += tap[k * source_channels] * weights[k];
                }
                out[x * channels + c] = clip8(accum);
            }
        }
    }

    ByteImage resized{};
    resized.size = {region.width, region.height};
    resized.channels = channels;
    resized.pixels.resize(static_cast<std::size_t>(region.height) * row_values);
    std::vector<std::int32_t> accum(row_values);
    for (int y = 0; y < region.height; ++y) {
        const int ymin = y_bound(region.y + y, 0);
        const int count = y_bound(region.y + y, 1);
        const std::int32_t* weights =
            y_coeffs.weights.data() +
            static_cast<std::size_t>(region.y + y) * y_coeffs.kernel_size;
        std::fill(accum.begin(), accum.end(), rounding);
        for (int k = 0; k < count; ++k) {
            const std::uint8_t* in =
                horizontal.data() +
                static_cast<std::size_t>(ymin + k - row_begin) * row_values;
            const std::int32_t weight = weights[k];
            for (std::size_t i = 0; i < row_values; ++i) {
                accum[i] += in[i] * weight;
            }
        }

        std::uint8_t* out =
            resized.pixels.data() + static_cast<std::size_t>(y) * row_values;
        for (std::size_t i = 0; i < row_values; ++i) {
            out[i] = clip8(accum[i]);
        }
    }

    return resized;
}

Result<ImageDebugBuffer> resize_classification_image(const ImageView& image,
                                                     const PreprocessPolicy& policy,
                                                     Size2i resized_size) {
    if (image.empty()) {
        return {.error = make_error(
                    ErrorCode::invalid_argument,
                    "Classification resize source image must not be empty.",
                    ErrorContext{
                        .component = std::string{"classification_resize"}})};
    }
    if (resized_size.empty()) {
        return {.error = make_error(
                    ErrorCode::invalid_argument,
                    "Classification resize target size must not be empty.",
                    ErrorContext{
                        .component = std::string{"classification_resize"}})};
    }

    const ByteImage pixels =
        resize_classification_region(image, policy, resized_size,
                                     RectI{.x = 0,
                                           .y = 0,
                                           .width = resized_size.width,
                                           .height = resized_size.height});

    ImageDebugBuffer resized{};
    resized.size = resized_size;
    resized.channels = pixels.channels;
    resized.values.assign(pixels.pixels.begin(), pixels.pixels.end());
    return {.value = std::move(resized), .error = {}};
}

}  // namespace yolo::detail
