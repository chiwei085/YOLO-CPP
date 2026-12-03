#include "yolo/detail/image_preprocess.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "yolo/detail/classification_resize.hpp"
#include "yolo/detail/image_resize.hpp"

namespace yolo
{

PreprocessPolicy make_detection_preprocess_policy(Size2i target_size) {
    return PreprocessPolicy{
        .target_size = target_size,
        .resize_mode = ResizeMode::letterbox,
        .output_format = PixelFormat::rgb8,
        .color_conversion = ColorConversion::swap_rb,
        .normalize =
            NormalizeSpec{
                .input_scale = 255.0F,
                .mean = {0.0F, 0.0F, 0.0F, 0.0F},
                .std = {1.0F, 1.0F, 1.0F, 1.0F},
            },
        .tensor_layout = TensorLayout::nchw,
        .pad_value = {114.0F, 114.0F, 114.0F, 0.0F},
    };
}

PreprocessPolicy make_classification_preprocess_policy(Size2i target_size) {
    return PreprocessPolicy{
        .target_size = target_size,
        .resize_mode = ResizeMode::resize_crop,
        .output_format = PixelFormat::rgb8,
        .color_conversion = ColorConversion::swap_rb,
        .normalize =
            NormalizeSpec{
                .input_scale = 255.0F,
                .mean = {0.0F, 0.0F, 0.0F, 0.0F},
                .std = {1.0F, 1.0F, 1.0F, 1.0F},
            },
        .tensor_layout = TensorLayout::nchw,
        .pad_value = {0.0F, 0.0F, 0.0F, 0.0F},
    };
}

}  // namespace yolo

namespace yolo::detail
{
namespace
{

float normalize_channel(float value, const NormalizeSpec& normalize,
                        std::size_t channel) {
    const float scaled = value / normalize.input_scale;
    return (scaled - normalize.mean[channel]) / normalize.std[channel];
}

std::size_t image_index(int width, int channels, int x, int y, int c) {
    return (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
            static_cast<std::size_t>(x)) *
               static_cast<std::size_t>(channels) +
           static_cast<std::size_t>(c);
}

// The 8-bit pixels that fill the tensor's content rectangle, read in place.
struct Content
{
    const std::uint8_t* data{nullptr};
    std::ptrdiff_t stride{0};
    int pixel_bytes{0};
    Size2i size{};
    // Byte of a pixel each output channel reads; -1 is a constant zero.
    std::array<int, 4> channel_map{0, 1, 2, 3};
    // The output is one gray channel mixed from the pixel's B, G and R.
    bool mix_gray{false};
};

// Normalize `content` into the tensor at (left, top) and fill the rest with
// the policy's pad value.
void write_tensor(float* tensor, const PreprocessPolicy& policy, int channels,
                  const Content& content, int left, int top) {
    const int width = policy.target_size.width;
    const int height = policy.target_size.height;
    const bool planar = policy.tensor_layout == TensorLayout::nchw;
    const std::size_t plane = static_cast<std::size_t>(width) * height;
    const std::size_t step = planar ? 1U : static_cast<std::size_t>(channels);

    for (int c = 0; c < channels; ++c) {
        const auto channel = static_cast<std::size_t>(c);
        const float pad = normalize_channel(policy.pad_value[channel],
                                            policy.normalize, channel);
        const int offset = content.channel_map[channel];

        // Every 8-bit value normalized once, exactly as a per-pixel divide.
        std::array<float, 256> lut{};
        for (std::size_t value = 0; value < lut.size(); ++value) {
            lut[value] = normalize_channel(static_cast<float>(value),
                                           policy.normalize, channel);
        }

        float* out = tensor + (planar ? channel * plane : channel);
        for (int y = 0; y < height; ++y) {
            float* row = out + static_cast<std::size_t>(y) * width * step;
            const int content_y = y - top;
            if (content_y < 0 || content_y >= content.size.height) {
                for (int x = 0; x < width; ++x) {
                    row[static_cast<std::size_t>(x) * step] = pad;
                }
                continue;
            }

            for (int x = 0; x < left; ++x) {
                row[static_cast<std::size_t>(x) * step] = pad;
            }
            for (int x = left + content.size.width; x < width; ++x) {
                row[static_cast<std::size_t>(x) * step] = pad;
            }

            const std::uint8_t* pixels =
                content.data + content_y * content.stride;
            float* content_row = row + static_cast<std::size_t>(left) * step;
            if (content.mix_gray) {
                const std::array<int, 4>& bgr = content.channel_map;
                for (int x = 0; x < content.size.width; ++x) {
                    const std::uint8_t* pixel =
                        pixels + x * content.pixel_bytes;
                    const float gray =
                        0.114F * static_cast<float>(pixel[bgr[0]]) +
                        0.587F * static_cast<float>(pixel[bgr[1]]) +
                        0.299F * static_cast<float>(pixel[bgr[2]]);
                    content_row[static_cast<std::size_t>(x) * step] =
                        normalize_channel(gray, policy.normalize, channel);
                }
            }
            else if (offset < 0) {
                const float zero = lut[0];
                for (int x = 0; x < content.size.width; ++x) {
                    content_row[static_cast<std::size_t>(x) * step] = zero;
                }
            }
            else {
                const std::uint8_t* value = pixels + offset;
                for (int x = 0; x < content.size.width; ++x) {
                    content_row[static_cast<std::size_t>(x) * step] =
                        lut[value[x * content.pixel_bytes]];
                }
            }
        }
    }
}

PreprocessRecord build_record(const ImageView& image,
                              const PreprocessPolicy& policy) {
    PreprocessRecord record{};
    record.source_size = image.size;
    record.target_size = policy.target_size;
    record.source_format = image.format;
    record.output_format = policy.output_format;
    record.color_conversion = policy.color_conversion;
    record.normalize = policy.normalize;
    record.resize_mode = policy.resize_mode;
    record.tensor_layout = policy.tensor_layout;

    if (policy.resize_mode == ResizeMode::letterbox) {
        // As Ultralytics' LetterBox: the gain in double precision, and
        // Python's round-half-to-even for the unpadded size.
        const double scale = std::min(
            static_cast<double>(policy.target_size.width) / image.size.width,
            static_cast<double>(policy.target_size.height) / image.size.height);
        record.resize_scale = {static_cast<float>(scale),
                               static_cast<float>(scale)};
        record.resized_size = {
            std::max(
                1, static_cast<int>(std::nearbyint(image.size.width * scale))),
            std::max(1, static_cast<int>(
                            std::nearbyint(image.size.height * scale)))};
        const int pad_x = policy.target_size.width - record.resized_size.width;
        const int pad_y =
            policy.target_size.height - record.resized_size.height;
        record.padding = {pad_x / 2, pad_y / 2, pad_x - pad_x / 2,
                          pad_y - pad_y / 2};
    }
    else if (policy.resize_mode == ResizeMode::resize_crop) {
        float scale = 1.0F;
        if (image.size.width >= image.size.height) {
            scale = static_cast<float>(policy.target_size.height) /
                    static_cast<float>(image.size.height);
            record.resized_size = {
                std::max(1, static_cast<int>(image.size.width * scale)),
                policy.target_size.height};
        }
        else {
            scale = static_cast<float>(policy.target_size.width) /
                    static_cast<float>(image.size.width);
            record.resized_size = {
                policy.target_size.width,
                std::max(1, static_cast<int>(image.size.height * scale))};
        }
        record.resize_scale = {scale, scale};
        record.crop = RectI{
            .x = std::max(
                0, (record.resized_size.width - policy.target_size.width) / 2),
            .y = std::max(
                0,
                (record.resized_size.height - policy.target_size.height) / 2),
            .width = policy.target_size.width,
            .height = policy.target_size.height,
        };
    }
    else {
        record.resize_scale = {
            static_cast<float>(policy.target_size.width) / image.size.width,
            static_cast<float>(policy.target_size.height) / image.size.height};
        record.resized_size = policy.target_size;
    }

    return record;
}

}  // namespace

Result<PreprocessedImage> preprocess_image(const ImageView& image,
                                           const PreprocessPolicy& policy,
                                           std::string_view input_name) {
    if (image.empty()) {
        return {
            .error = make_error(
                ErrorCode::invalid_argument, "Input image must not be empty.",
                ErrorContext{.component = std::string{"image_preprocess"}})};
    }

    // The view comes from the caller: make sure its buffer holds the image it
    // declares before anything reads through it.
    const std::ptrdiff_t row_bytes =
        static_cast<std::ptrdiff_t>(image.size.width) * image.channels();
    const std::size_t required_bytes =
        static_cast<std::size_t>(image.stride_bytes) *
            static_cast<std::size_t>(image.size.height - 1) +
        static_cast<std::size_t>(row_bytes);
    if (image.stride_bytes < row_bytes || image.bytes.size() < required_bytes) {
        return {.error = make_error(
                    ErrorCode::invalid_argument,
                    "Input image buffer is smaller than its size and stride "
                    "declare.",
                    ErrorContext{
                        .component = std::string{"image_preprocess"},
                        .expected = "stride >= " + std::to_string(row_bytes) +
                                    ", " + std::to_string(required_bytes) +
                                    " bytes",
                        .actual = "stride " +
                                  std::to_string(image.stride_bytes) + ", " +
                                  std::to_string(image.bytes.size()) + " bytes",
                    })};
    }

    if (policy.target_size.empty()) {
        return {.error = make_error(ErrorCode::invalid_argument,
                                    "Preprocess target size must not be empty.",
                                    ErrorContext{.component = std::string{
                                                     "image_preprocess"}})};
    }

    const int channels = channel_count(policy.output_format);
    if (channels <= 0) {
        return {
            .error = make_error(
                ErrorCode::invalid_argument,
                "Unsupported preprocess output pixel format.",
                ErrorContext{.component = std::string{"image_preprocess"}})};
    }

    PreprocessedImage preprocessed{};
    preprocessed.record = build_record(image, policy);
    const PreprocessRecord& record = preprocessed.record;
    preprocessed.tensor.info.name = std::string{input_name};
    preprocessed.tensor.info.data_type = TensorDataType::float32;
    if (policy.tensor_layout == TensorLayout::nchw) {
        preprocessed.tensor.info.shape.dims = {
            TensorDimension::fixed(1), TensorDimension::fixed(channels),
            TensorDimension::fixed(policy.target_size.height),
            TensorDimension::fixed(policy.target_size.width)};
    }
    else {
        preprocessed.tensor.info.shape.dims = {
            TensorDimension::fixed(1),
            TensorDimension::fixed(policy.target_size.height),
            TensorDimension::fixed(policy.target_size.width),
            TensorDimension::fixed(channels)};
    }

    preprocessed.tensor.values.resize(
        *preprocessed.tensor.info.shape.element_count());

    // Resample in 8 bits, as Ultralytics does, then normalize into the tensor.
    ByteImage resized{};
    Content content{};
    if (policy.resize_mode == ResizeMode::resize_crop) {
        resized = resize_classification_region(
            image, policy, record.resized_size, *record.crop);
        content = {.data = resized.pixels.data(),
                   .stride = static_cast<std::ptrdiff_t>(resized.size.width) *
                             resized.channels,
                   .pixel_bytes = resized.channels,
                   .size = resized.size};
    }
    else {
        const int source_channels = image.channels();
        content = {
            .data = reinterpret_cast<const std::uint8_t*>(image.bytes.data()),
            .stride = image.stride_bytes,
            .pixel_bytes = source_channels,
            .size = image.size,
            .channel_map = source_channel_map(
                image.format, policy.output_format == PixelFormat::gray8
                                  ? ColorConversion::none
                                  : policy.color_conversion),
            .mix_gray = policy.output_format == PixelFormat::gray8,
        };
        if (record.resized_size.width != image.size.width ||
            record.resized_size.height != image.size.height) {
            resized.size = record.resized_size;
            resized.channels = source_channels;
            resized.pixels.resize(static_cast<std::size_t>(resized.size.width) *
                                  resized.size.height * source_channels);
            content.stride = static_cast<std::ptrdiff_t>(resized.size.width) *
                             source_channels;
            resize_bilinear_u8(content.data, image.size, image.stride_bytes,
                               source_channels, resized.pixels.data(),
                               resized.size, content.stride);
            content.data = resized.pixels.data();
            content.size = resized.size;
        }
    }

    write_tensor(preprocessed.tensor.values.data(), policy, channels, content,
                 record.padding.left, record.padding.top);

    return {.value = std::move(preprocessed), .error = {}};
}

Result<ClassificationPreprocessTrace> trace_classification_preprocess(
    const ImageView& image, const PreprocessPolicy& policy,
    std::string_view input_name) {
    if (policy.resize_mode != ResizeMode::resize_crop) {
        return {.error = make_error(
                    ErrorCode::invalid_argument,
                    "Classification preprocess trace expects resize-crop "
                    "policy.",
                    ErrorContext{
                        .component = std::string{"image_preprocess"}})};
    }

    auto preprocessed_result = preprocess_image(image, policy, input_name);
    if (!preprocessed_result.ok()) {
        return {.error = preprocessed_result.error};
    }

    const PreprocessRecord& record = preprocessed_result.value->record;
    const int channels = channel_count(policy.output_format);

    ClassificationPreprocessTrace trace{};
    trace.source_size = image.size;
    trace.target_size = policy.target_size;
    trace.resized_size = record.resized_size;
    trace.crop = record.crop;
    trace.record = record;
    trace.tensor = preprocessed_result.value->tensor;
    auto resized_result =
        resize_classification_image(image, policy, record.resized_size);
    if (!resized_result.ok()) {
        return {.error = resized_result.error};
    }
    trace.resized_image = std::move(*resized_result.value);

    trace.cropped_image.size = policy.target_size;
    trace.cropped_image.channels = channels;
    trace.cropped_image.values.resize(
        static_cast<std::size_t>(policy.target_size.width) *
        static_cast<std::size_t>(policy.target_size.height) *
        static_cast<std::size_t>(channels));

    for (int y = 0; y < policy.target_size.height; ++y) {
        for (int x = 0; x < policy.target_size.width; ++x) {
            const int crop_x = record.crop->x + x;
            const int crop_y = record.crop->y + y;
            for (int c = 0; c < channels; ++c) {
                trace.cropped_image.values[image_index(
                    policy.target_size.width, channels, x, y, c)] =
                    trace.resized_image.values[image_index(
                        record.resized_size.width, channels, crop_x, crop_y, c)];
            }
        }
    }

    return {.value = std::move(trace), .error = {}};
}

}  // namespace yolo::detail
