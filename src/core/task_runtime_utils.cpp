#include "yolo/detail/task_runtime_utils.hpp"

#include <algorithm>
#include <utility>

namespace yolo::detail
{

std::string provider_name(ExecutionProvider provider) {
    switch (provider) {
        case ExecutionProvider::cpu:
            return "cpu";
        case ExecutionProvider::cuda:
            return "cuda";
        case ExecutionProvider::tensorrt:
            return "tensorrt";
    }

    return "unknown";
}

std::string provider_name_from_options(const SessionOptions& options) {
    if (options.providers.empty()) {
        return "cpu";
    }

    return provider_name(options.providers.front().provider);
}

bool is_image_like_input(const TensorInfo& input) noexcept {
    if (input.shape.rank() != 4) {
        return false;
    }

    const auto& dims = input.shape.dims;

    const auto is_channel_dim = [](const TensorDimension& dim) {
        return dim.value.has_value() &&
               (*dim.value == 1 || *dim.value == 3 || *dim.value == 4);
    };

    const bool nchw = is_channel_dim(dims[1]);
    const bool nhwc = is_channel_dim(dims[3]);
    return nchw || nhwc;
}

Result<TensorInfo> select_primary_input(const std::vector<TensorInfo>& inputs,
                                        std::string_view component) {
    if (inputs.empty()) {
        return {.error = make_error(
                    ErrorCode::invalid_state,
                    "Runtime engine has no input tensor metadata.",
                    ErrorContext{.component = std::string{component}})};
    }

    if (inputs.size() == 1) {
        return {.value = inputs.front(), .error = {}};
    }

    for (const TensorInfo& input : inputs) {
        if (is_image_like_input(input)) {
            return {.value = input, .error = {}};
        }
    }

    return {.error = make_error(
                ErrorCode::unsupported_model,
                "No image-like primary input tensor could be selected.",
                ErrorContext{
                    .component = std::string{component},
                    .expected = std::string{"at least one rank-4 image input"},
                    .actual = std::to_string(inputs.size()) + " candidate inputs",
                })};
}

Result<TensorInfo> select_primary_input(const RuntimeEngine& engine,
                                        std::string_view component) {
    return select_primary_input(engine.description().inputs, component);
}

Result<TensorInfo> validate_primary_input(
    const TensorInfo& input, std::string_view component,
    std::optional<std::string_view> expected_name) {
    if (expected_name.has_value() && input.name != *expected_name) {
        return {.error = make_error(
                    ErrorCode::invalid_argument,
                    "Primary input tensor name does not match the expected binding.",
                    ErrorContext{
                        .component = std::string{component},
                        .input_name = input.name,
                        .expected = std::string{*expected_name},
                        .actual = input.name,
                    })};
    }

    if (input.data_type != TensorDataType::float32) {
        return {.error = make_error(
                    ErrorCode::type_mismatch,
                    "Primary input tensor must use float32 data.",
                    ErrorContext{
                        .component = std::string{component},
                        .input_name = input.name,
                        .expected = std::string{"float32"},
                        .actual = format_data_type(input.data_type),
                    })};
    }

    if (input.shape.rank() != 4) {
        return {.error = make_error(
                    ErrorCode::shape_mismatch,
                    "Primary input tensor must be rank-4.",
                    ErrorContext{
                        .component = std::string{component},
                        .input_name = input.name,
                        .expected = std::string{"rank 4"},
                        .actual = std::to_string(input.shape.rank()),
                    })};
    }

    if (!is_image_like_input(input)) {
        return {.error = make_error(
                    ErrorCode::unsupported_model,
                    "Primary input tensor is not image-like.",
                    ErrorContext{
                        .component = std::string{component},
                        .input_name = input.name,
                        .expected = std::string{"NCHW or NHWC image tensor"},
                    })};
    }

    return {.value = input, .error = {}};
}

Result<std::int64_t> require_positive_dimension(const TensorInfo& info,
                                                std::size_t index,
                                                std::string_view component,
                                                std::string_view dimension_label) {
    if (index >= info.shape.dims.size()) {
        return {.error = make_error(
                    ErrorCode::shape_mismatch,
                    "Tensor rank is smaller than the requested dimension.",
                    ErrorContext{
                        .component = std::string{component},
                        .input_name = info.name,
                        .expected = std::string{dimension_label},
                        .actual = std::to_string(info.shape.rank()),
                    })};
    }

    const TensorDimension& dimension = info.shape.dims[index];
    if (!dimension.value.has_value()) {
        return {.error = make_error(
                    ErrorCode::shape_mismatch,
                    "Tensor dimension must be static.",
                    ErrorContext{
                        .component = std::string{component},
                        .input_name = info.name,
                        .expected = std::string{"static "} +
                                        std::string{dimension_label},
                        .actual = std::string{"dynamic"},
                    })};
    }

    if (*dimension.value <= 0) {
        return {.error = make_error(
                    ErrorCode::shape_mismatch,
                    "Tensor dimension must be positive.",
                    ErrorContext{
                        .component = std::string{component},
                        .input_name = info.name,
                        .expected = std::string{"positive "} +
                                        std::string{dimension_label},
                        .actual = std::to_string(*dimension.value),
                    })};
    }

    return {.value = *dimension.value, .error = {}};
}

Result<std::int64_t> require_count(std::optional<std::size_t> count,
                                   std::string_view component,
                                   std::string_view count_label) {
    if (!count.has_value()) {
        return {.error = make_error(
                    ErrorCode::shape_mismatch,
                    "Count must be known and non-dynamic.",
                    ErrorContext{
                        .component = std::string{component},
                        .expected = std::string{"static "} +
                                        std::string{count_label},
                        .actual = std::string{"dynamic"},
                    })};
    }

    if (*count == 0U) {
        return {.error = make_error(
                    ErrorCode::shape_mismatch,
                    "Count must be greater than zero.",
                    ErrorContext{
                        .component = std::string{component},
                        .expected = std::string{"positive "} +
                                        std::string{count_label},
                        .actual = std::string{"0"},
                    })};
    }

    return {.value = static_cast<std::int64_t>(*count), .error = {}};
}

InferenceMetadata make_common_metadata(
    TaskKind task, const ModelSpec& model, const PreprocessRecord& preprocessed,
    const SessionOptions& session, std::vector<TensorInfo> outputs,
    std::optional<ClassificationScoreSemantics> score_semantics,
    std::optional<ClassificationScoreSemantics> source_score_semantics) {
    return InferenceMetadata{
        .task = task,
        .model_name = model.model_name,
        .adapter_name = model.adapter,
        .provider_name = provider_name_from_options(session),
        .original_image_size = preprocessed.source_size,
        .preprocess = preprocessed,
        .outputs = std::move(outputs),
        .classification_score_semantics = score_semantics,
        .source_classification_score_semantics = source_score_semantics,
        .latency_ms = std::nullopt,
    };
}

InferenceMetadata make_task_metadata(
    TaskKind task, const RuntimeEngine& engine,
    const PreprocessedImage& preprocessed, const SessionOptions& session,
    std::optional<ClassificationScoreSemantics> score_semantics,
    std::optional<ClassificationScoreSemantics> source_score_semantics) {
    return make_common_metadata(task, engine.model(), preprocessed.record,
                                session, engine.description().outputs,
                                score_semantics, source_score_semantics);
}

InferenceMetadata make_raw_metadata(const ModelSpec& model,
                                    const PreprocessedImage& preprocessed,
                                    const SessionOptions& session,
                                    const RawOutputTensors& outputs) {
    std::vector<TensorInfo> output_infos{};
    output_infos.reserve(outputs.size());
    for (const auto& output : outputs) {
        output_infos.push_back(output.info);
    }

    return make_common_metadata(model.task, model, preprocessed.record, session,
                                std::move(output_infos));
}

BestClasses best_classes_by_channel(const float* scores,
                                    std::size_t proposal_count,
                                    std::size_t class_count) {
    BestClasses best{.scores = std::vector<float>(proposal_count, 0.0F),
                     .ids = std::vector<ClassId>(proposal_count, 0)};
    // One class at a time: each pass reads a contiguous run of the tensor.
    for (std::size_t c = 0; c < class_count; ++c) {
        const float* channel = scores + c * proposal_count;
        for (std::size_t i = 0; i < proposal_count; ++i) {
            if (channel[i] > best.scores[i]) {
                best.scores[i] = channel[i];
                best.ids[i] = static_cast<ClassId>(c);
            }
        }
    }

    return best;
}

float intersection_over_union(const RectF& a, const RectF& b) {
    const float x1 = std::max(a.x, b.x);
    const float y1 = std::max(a.y, b.y);
    const float x2 = std::min(a.x + a.width, b.x + b.width);
    const float y2 = std::min(a.y + a.height, b.y + b.height);
    const float w = std::max(0.0F, x2 - x1);
    const float h = std::max(0.0F, y2 - y1);
    const float inter = w * h;
    const float denom = a.area() + b.area() - inter;
    return denom > 0.0F ? inter / denom : 0.0F;
}

RectF unmap_rect(const RectF& rect, const PreprocessRecord& record) {
    RectF unmapped = rect;
    if (record.resize_mode == ResizeMode::letterbox) {
        unmapped.x = (unmapped.x - record.padding.left) / record.resize_scale.x;
        unmapped.y = (unmapped.y - record.padding.top) / record.resize_scale.y;
        unmapped.width /= record.resize_scale.x;
        unmapped.height /= record.resize_scale.y;
    }
    else if (record.resize_mode == ResizeMode::resize_crop && record.crop) {
        unmapped.x = (unmapped.x + record.crop->x) / record.resize_scale.x;
        unmapped.y = (unmapped.y + record.crop->y) / record.resize_scale.y;
        unmapped.width /= record.resize_scale.x;
        unmapped.height /= record.resize_scale.y;
    }
    else {
        unmapped.x /= record.resize_scale.x;
        unmapped.y /= record.resize_scale.y;
        unmapped.width /= record.resize_scale.x;
        unmapped.height /= record.resize_scale.y;
    }

    unmapped.x = std::clamp(unmapped.x, 0.0F,
                            static_cast<float>(record.source_size.width));
    unmapped.y = std::clamp(unmapped.y, 0.0F,
                            static_cast<float>(record.source_size.height));
    unmapped.width =
        std::clamp(unmapped.width, 0.0F,
                   static_cast<float>(record.source_size.width) - unmapped.x);
    unmapped.height =
        std::clamp(unmapped.height, 0.0F,
                   static_cast<float>(record.source_size.height) - unmapped.y);
    return unmapped;
}

Point2f unmap_point(const Point2f& point, const PreprocessRecord& record) {
    Point2f unmapped = point;
    if (record.resize_mode == ResizeMode::letterbox) {
        unmapped.x = (unmapped.x - record.padding.left) / record.resize_scale.x;
        unmapped.y = (unmapped.y - record.padding.top) / record.resize_scale.y;
    }
    else if (record.resize_mode == ResizeMode::resize_crop && record.crop) {
        unmapped.x = (unmapped.x + record.crop->x) / record.resize_scale.x;
        unmapped.y = (unmapped.y + record.crop->y) / record.resize_scale.y;
    }
    else {
        unmapped.x /= record.resize_scale.x;
        unmapped.y /= record.resize_scale.y;
    }

    unmapped.x = std::clamp(unmapped.x, 0.0F,
                            static_cast<float>(record.source_size.width));
    unmapped.y = std::clamp(unmapped.y, 0.0F,
                            static_cast<float>(record.source_size.height));
    return unmapped;
}

RectF xywh_to_rect(float cx, float cy, float w, float h) {
    return RectF{
        .x = cx - w * 0.5F,
        .y = cy - h * 0.5F,
        .width = w,
        .height = h,
    };
}

std::optional<std::string> label_for(const ModelSpec& spec, ClassId class_id) {
    const std::size_t index = static_cast<std::size_t>(class_id);
    if (index < spec.labels.size()) {
        return spec.labels[index];
    }

    return std::nullopt;
}

EngineRun run_engine_on_image(const RuntimeEngine& engine,
                              const PreprocessPolicy& policy,
                              const ImageView& image,
                              std::string_view component) {
    auto input_info_result = select_primary_input(engine, component);
    if (!input_info_result.ok()) {
        return {.error = std::move(input_info_result.error)};
    }

    auto preprocess_result =
        preprocess_image(image, policy, input_info_result.value->name);
    if (!preprocess_result.ok()) {
        return {.error = std::move(preprocess_result.error)};
    }

    EngineRun run{.preprocessed = std::move(*preprocess_result.value)};
    auto outputs_result = engine.run(RawInputTensor{
        .info = run.preprocessed->tensor.info,
        .bytes = run.preprocessed->tensor.bytes(),
    });
    if (!outputs_result.ok()) {
        run.error = std::move(outputs_result.error);
        return run;
    }

    run.outputs = std::move(*outputs_result.value);
    return run;
}

}  // namespace yolo::detail
