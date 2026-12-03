#include "yolo/tasks/segmentation.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <utility>

#include "yolo/adapters/ultralytics.hpp"
#include "yolo/detail/engine.hpp"
#include "yolo/detail/image_preprocess.hpp"
#include "yolo/detail/segmentation_runtime.hpp"
#include "yolo/detail/task_factory.hpp"
#include "yolo/detail/task_runtime.hpp"
#include "yolo/detail/task_runtime_utils.hpp"

namespace yolo
{
namespace
{

using adapters::ultralytics::AdapterBindingSpec;
using adapters::ultralytics::DetectionHeadLayout;
using adapters::ultralytics::OutputRole;

float sigmoid(float value) { return 1.0F / (1.0F + std::exp(-value)); }

// One axis of a mask pixel's position in the proto tensor.
struct ProtoTap
{
    int first{0};
    int second{0};
    float fraction{0.0F};
    bool inside{false};  // within the candidate's box
};

// The proto taps of source pixels [begin, end) along one axis. `offset` is
// what preprocessing added on this axis: the letterbox pad, or minus the crop.
std::vector<ProtoTap> proto_taps(int begin, int end, float scale, float offset,
                                 float box_min, float box_extent,
                                 int proto_extent, int target_extent) {
    std::vector<ProtoTap> taps(
        static_cast<std::size_t>(std::max(0, end - begin)));
    for (int source = begin; source < end; ++source) {
        const float model =
            (static_cast<float>(source) + 0.5F) * scale - 0.5F + offset;
        ProtoTap& tap = taps[static_cast<std::size_t>(source - begin)];
        tap.inside = model >= box_min && model < box_min + box_extent;
        const float position =
            std::clamp(((model + 0.5F) * static_cast<float>(proto_extent) /
                        static_cast<float>(target_extent)) -
                           0.5F,
                       0.0F, static_cast<float>(proto_extent - 1));
        tap.first = static_cast<int>(std::floor(position));
        tap.second = std::min(tap.first + 1, proto_extent - 1);
        tap.fraction = position - static_cast<float>(tap.first);
    }

    return taps;
}

std::size_t proto_index(const detail::ProtoMaskTensor& proto,
                        std::size_t channel, int y, int x) {
    return (channel * static_cast<std::size_t>(proto.size.height) +
            static_cast<std::size_t>(y)) *
               static_cast<std::size_t>(proto.size.width) +
           static_cast<std::size_t>(x);
}

struct SegmentationTraits
{
    using Interface = Segmenter;
    using Output = SegmentationResult;
    using Options = SegmentationOptions;
    using DecodeSpec = detail::SegmentationDecodeSpec;

    static constexpr TaskKind task = TaskKind::seg;
    static constexpr std::string_view component = "segmentation";
    static constexpr std::string_view display_name = "Segmentation";

    static Result<DecodeSpec> decode_spec(const AdapterBindingSpec& binding) {
        return detail::segmentation_decode_spec_from_binding(binding);
    }

    static Result<AdapterBindingSpec> probe(
        const ModelSpec& spec, const detail::SessionDescription& model) {
        return adapters::ultralytics::probe_segmentation(spec, model.inputs,
                                                         model.outputs);
    }

    static Output finish(const detail::RawOutputTensors& outputs,
                         const DecodeSpec& decode_spec,
                         const PreprocessRecord& record, const Options& options,
                         const ModelSpec& model) {
        auto decoded = detail::decode_segmentation(
            outputs, decode_spec, options.confidence_threshold);
        if (!decoded.ok()) {
            return {.error = std::move(decoded.error)};
        }

        return {.instances = detail::postprocess_segmentation(
                    std::move(decoded.value->candidates), decoded.value->proto,
                    record, options, model)};
    }
};

using RuntimeSegmenter = detail::TaskRuntime<SegmentationTraits>;

}  // namespace

std::unique_ptr<Segmenter> create_segmenter(ModelSpec spec,
                                            SessionOptions session,
                                            SegmentationOptions options) {
    return RuntimeSegmenter::create(std::move(spec), std::move(session),
                                    std::move(options));
}

namespace detail
{

Result<SegmentationDecodeSpec> segmentation_decode_spec_from_binding(
    const adapters::ultralytics::AdapterBindingSpec& binding) {
    if (!binding.segmentation.has_value()) {
        return {.error = make_error(
                    ErrorCode::invalid_state,
                    "Segmentation runtime requires a segmentation binding "
                    "spec.",
                    ErrorContext{
                        .component = std::string{"segmentation"}})};
    }

    std::optional<std::size_t> prediction_index{};
    std::optional<std::size_t> proto_index{};
    std::optional<Size2i> proto_size{};
    for (const auto& output : binding.outputs) {
        if (output.role == OutputRole::predictions) {
            prediction_index = output.index;
        }
        else if (output.role == OutputRole::proto) {
            proto_index = output.index;
            if (output.shape.rank() == 4 &&
                output.shape.dims[2].value.has_value() &&
                output.shape.dims[3].value.has_value()) {
                proto_size = Size2i{
                    .width = static_cast<int>(*output.shape.dims[3].value),
                    .height = static_cast<int>(*output.shape.dims[2].value),
                };
            }
        }
    }

    if (!prediction_index.has_value() || !proto_index.has_value() ||
        !proto_size.has_value()) {
        return {.error = make_error(
                    ErrorCode::invalid_state,
                    "Segmentation binding must expose prediction and proto "
                    "outputs.",
                    ErrorContext{
                        .component = std::string{"segmentation"}})};
    }

    const DetectionLayout layout = binding.segmentation->layout;

    return {.value = SegmentationDecodeSpec{
                .output_index = *prediction_index,
                .proto_output_index = *proto_index,
                .layout = layout,
                .proposal_count = binding.segmentation->proposal_count,
                .class_count = binding.segmentation->class_count,
                .mask_channel_count = binding.segmentation->mask_channel_count,
                .proto_size = *proto_size,
            },
            .error = {}};
}

Result<DecodedSegmentation> decode_segmentation(
    const RawOutputTensors& outputs, const SegmentationDecodeSpec& spec,
    float min_score) {
    if (spec.output_index >= outputs.size() ||
        spec.proto_output_index >= outputs.size()) {
        return {.error = make_error(
                    ErrorCode::shape_mismatch,
                    "Segmentation binding points to a missing output tensor.",
                    ErrorContext{
                        .component = std::string{"segmentation_decoder"},
                        .expected =
                            std::to_string(std::max(spec.output_index,
                                                    spec.proto_output_index) +
                                           1) +
                            " output tensors",
                        .actual = std::to_string(outputs.size()) +
                                  " output tensors",
                    })};
    }

    auto proto_values_result = copy_float_tensor_data(
        outputs[spec.proto_output_index], "segmentation_decoder");
    if (!proto_values_result.ok()) {
        return {.error = proto_values_result.error};
    }

    const TensorInfo& proto_info = outputs[spec.proto_output_index].info;
    if (proto_info.shape.rank() != 4 ||
        !proto_info.shape.dims[1].value.has_value() ||
        !proto_info.shape.dims[2].value.has_value() ||
        !proto_info.shape.dims[3].value.has_value()) {
        return {.error = make_error(
                    ErrorCode::shape_mismatch,
                    "Segmentation proto tensor must have rank 4 with static "
                    "dimensions.",
                    ErrorContext{
                        .component = std::string{"segmentation_decoder"},
                        .output_name = proto_info.name,
                        .actual = format_shape(proto_info.shape),
                    })};
    }

    if (static_cast<std::size_t>(*proto_info.shape.dims[1].value) !=
        spec.mask_channel_count) {
        return {.error = make_error(
                    ErrorCode::shape_mismatch,
                    "Segmentation proto tensor channel count does not match "
                    "binding.",
                    ErrorContext{
                        .component = std::string{"segmentation_decoder"},
                        .output_name = proto_info.name,
                        .expected = std::to_string(spec.mask_channel_count),
                        .actual = std::to_string(
                            *proto_info.shape.dims[1].value),
                    })};
    }

    auto prediction_values_result =
        float_tensor_view(outputs[spec.output_index], "segmentation_decoder");
    if (!prediction_values_result.ok()) {
        return {.error = prediction_values_result.error};
    }

    const std::span<const float> values = *prediction_values_result.value;
    std::vector<SegmentationCandidate> candidates{};
    candidates.reserve(spec.proposal_count);
    const std::size_t stride = 4 + spec.class_count + spec.mask_channel_count;

    if (spec.layout == DetectionLayout::xywh_class_scores_last) {
        if (values.size() < spec.proposal_count * stride) {
            return {.error = make_error(
                        ErrorCode::shape_mismatch,
                        "Segmentation prediction tensor payload is smaller "
                        "than its decoded shape.",
                        ErrorContext{
                            .component = std::string{"segmentation_decoder"},
                            .output_name = outputs[spec.output_index].info.name,
                            .expected =
                                std::to_string(spec.proposal_count * stride),
                            .actual = std::to_string(values.size()),
                        })};
        }

        for (std::size_t i = 0; i < spec.proposal_count; ++i) {
            const float* row = values.data() + i * stride;
            auto class_begin = row + 4;
            auto class_end = row + 4 + spec.class_count;
            const auto class_it = std::max_element(class_begin, class_end);
            const ClassId class_id = static_cast<ClassId>(
                std::distance(class_begin, class_it));
            const float best_score = class_it == class_end ? 0.0F : *class_it;
            if (best_score < min_score) {
                continue;
            }

            candidates.push_back(SegmentationCandidate{
                .bbox = xywh_to_rect(row[0], row[1], row[2], row[3]),
                .score = best_score,
                .class_id = class_id,
                .mask_coefficients = std::vector<float>(
                    row + 4 + spec.class_count, row + stride),
            });
        }
    }
    else if (spec.layout == DetectionLayout::xywh_class_scores_first) {
        const std::size_t proposal_stride = spec.proposal_count;
        const std::size_t required_values = proposal_stride * stride;
        if (values.size() < required_values) {
            return {.error = make_error(
                        ErrorCode::shape_mismatch,
                        "Segmentation prediction tensor payload is smaller "
                        "than its decoded shape.",
                        ErrorContext{
                            .component = std::string{"segmentation_decoder"},
                            .output_name = outputs[spec.output_index].info.name,
                            .expected = std::to_string(required_values),
                            .actual = std::to_string(values.size()),
                        })};
        }

        const BestClasses best =
            best_classes_by_channel(values.data() + proposal_stride * 4,
                                    proposal_stride, spec.class_count);
        for (std::size_t i = 0; i < spec.proposal_count; ++i) {
            const float best_score = best.scores[i];
            const ClassId class_id = best.ids[i];
            if (best_score < min_score) {
                continue;
            }

            std::vector<float> coefficients(spec.mask_channel_count, 0.0F);
            for (std::size_t m = 0; m < spec.mask_channel_count; ++m) {
                coefficients[m] = values[proposal_stride *
                                             (4 + spec.class_count + m) +
                                         i];
            }

            candidates.push_back(SegmentationCandidate{
                .bbox = xywh_to_rect(values[i], values[proposal_stride + i],
                                     values[proposal_stride * 2 + i],
                                     values[proposal_stride * 3 + i]),
                .score = best_score,
                .class_id = class_id,
                .mask_coefficients = std::move(coefficients),
            });
        }
    }
    else {
        return {.error = make_error(
                    ErrorCode::unsupported_model,
                    "Segmentation runtime does not support this output layout.",
                    ErrorContext{
                        .component = std::string{"segmentation_decoder"}})};
    }

    return {.value =
                DecodedSegmentation{
                    .candidates = std::move(candidates),
                    .proto =
                        ProtoMaskTensor{
                            .size = spec.proto_size,
                            .channel_count = spec.mask_channel_count,
                            .values = std::move(*proto_values_result.value),
                        },
                },
            .error = {}};
}

SegmentationMask project_segmentation_mask(const SegmentationCandidate& candidate,
                                           const ProtoMaskTensor& proto,
                                           const PreprocessRecord& record,
                                           float threshold) {
    SegmentationMask mask{};
    mask.size = record.source_size;
    mask.data.assign(static_cast<std::size_t>(std::max(0, record.source_size.width)) *
                         static_cast<std::size_t>(std::max(0, record.source_size.height)),
                     static_cast<std::uint8_t>(0));

    if (mask.size.empty() || proto.size.empty() || proto.channel_count == 0 ||
        candidate.mask_coefficients.size() != proto.channel_count) {
        return mask;
    }

    const RectF source_bbox = unmap_rect(candidate.bbox, record);
    const int x0 = std::max(0, static_cast<int>(std::floor(source_bbox.x)));
    const int y0 = std::max(0, static_cast<int>(std::floor(source_bbox.y)));
    const int x1 = std::min(mask.size.width,
                            static_cast<int>(std::ceil(source_bbox.x +
                                                       source_bbox.width)));
    const int y1 = std::min(mask.size.height,
                            static_cast<int>(std::ceil(source_bbox.y +
                                                       source_bbox.height)));
    if (x0 >= x1 || y0 >= y1) {
        return mask;
    }

    float offset_x = 0.0F;
    float offset_y = 0.0F;
    if (record.resize_mode == ResizeMode::letterbox) {
        offset_x = static_cast<float>(record.padding.left);
        offset_y = static_cast<float>(record.padding.top);
    }
    else if (record.resize_mode == ResizeMode::resize_crop && record.crop) {
        offset_x = -static_cast<float>(record.crop->x);
        offset_y = -static_cast<float>(record.crop->y);
    }

    const std::vector<ProtoTap> columns = proto_taps(
        x0, x1, record.resize_scale.x, offset_x, candidate.bbox.x,
        candidate.bbox.width, proto.size.width, record.target_size.width);
    const std::vector<ProtoTap> rows = proto_taps(
        y0, y1, record.resize_scale.y, offset_y, candidate.bbox.y,
        candidate.bbox.height, proto.size.height, record.target_size.height);

    // Mask logits for just the part of the proto tensor the box samples,
    // summed one channel at a time over contiguous rows.
    const int column_begin = columns.front().first;
    const int column_count = columns.back().second - column_begin + 1;
    const int row_begin = rows.front().first;
    const int row_count = rows.back().second - row_begin + 1;
    std::vector<float> logits(
        static_cast<std::size_t>(column_count) * row_count, 0.0F);
    for (std::size_t channel = 0; channel < proto.channel_count; ++channel) {
        const float coefficient = candidate.mask_coefficients[channel];
        for (int row = 0; row < row_count; ++row) {
            const float* in =
                proto.values.data() +
                proto_index(proto, channel, row_begin + row, column_begin);
            float* out =
                logits.data() + static_cast<std::size_t>(row) * column_count;
            for (int column = 0; column < column_count; ++column) {
                out[column] += coefficient * in[column];
            }
        }
    }

    for (int y = y0; y < y1; ++y) {
        const ProtoTap& row = rows[static_cast<std::size_t>(y - y0)];
        if (!row.inside) {
            continue;
        }

        const float* top =
            logits.data() +
            static_cast<std::size_t>(row.first - row_begin) * column_count;
        const float* bottom =
            logits.data() +
            static_cast<std::size_t>(row.second - row_begin) * column_count;
        std::uint8_t* out =
            mask.data.data() + static_cast<std::size_t>(y) * mask.size.width;
        for (int x = x0; x < x1; ++x) {
            const ProtoTap& column = columns[static_cast<std::size_t>(x - x0)];
            if (!column.inside) {
                continue;
            }

            const int first = column.first - column_begin;
            const int second = column.second - column_begin;
            const float dx = column.fraction;
            const float value =
                (top[first] * (1.0F - dx) + top[second] * dx) *
                    (1.0F - row.fraction) +
                (bottom[first] * (1.0F - dx) + bottom[second] * dx) *
                    row.fraction;
            // A logit at or below zero is a probability of at most one half.
            if (value > 0.0F ||
                (threshold < 0.5F && sigmoid(value) > threshold)) {
                out[x] = 1;
            }
        }
    }

    return mask;
}

std::vector<SegmentationInstance> postprocess_segmentation(
    std::vector<SegmentationCandidate> candidates, const ProtoMaskTensor& proto,
    const PreprocessRecord& record, const SegmentationOptions& options,
    const ModelSpec& spec) {
    candidates.erase(
        std::remove_if(candidates.begin(), candidates.end(),
                       [&](const SegmentationCandidate& candidate) {
                           return candidate.score <
                                      options.confidence_threshold ||
                                  candidate.bbox.width <= 0.0F ||
                                  candidate.bbox.height <= 0.0F;
                       }),
        candidates.end());

    std::sort(candidates.begin(), candidates.end(),
              [](const SegmentationCandidate& lhs,
                 const SegmentationCandidate& rhs) {
                  return lhs.score > rhs.score;
              });

    std::vector<SegmentationInstance> instances{};
    instances.reserve(std::min(options.max_detections, candidates.size()));
    std::vector<bool> suppressed(candidates.size(), false);
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (suppressed[i]) {
            continue;
        }

        instances.push_back(SegmentationInstance{
            .bbox = unmap_rect(candidates[i].bbox, record),
            .score = candidates[i].score,
            .class_id = candidates[i].class_id,
            .label = label_for(spec, candidates[i].class_id),
            .mask = project_segmentation_mask(candidates[i], proto, record),
        });
        if (instances.size() >= options.max_detections) {
            break;
        }

        for (std::size_t j = i + 1; j < candidates.size(); ++j) {
            if (suppressed[j] ||
                candidates[i].class_id != candidates[j].class_id) {
                continue;
            }

            if (intersection_over_union(candidates[i].bbox,
                                        candidates[j].bbox) >=
                options.nms_iou_threshold) {
                suppressed[j] = true;
            }
        }
    }

    return instances;
}

std::unique_ptr<Segmenter> create_segmenter_with_engine(
    AdapterBindingSpec binding, SessionOptions session,
    SegmentationOptions options, std::shared_ptr<RuntimeEngine> engine) {
    return RuntimeSegmenter::create_with_engine(
        std::move(binding), std::move(session), std::move(options),
        std::move(engine));
}

}  // namespace detail

}  // namespace yolo
