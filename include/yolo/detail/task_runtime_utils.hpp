#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "yolo/core/result.hpp"
#include "yolo/core/session_options.hpp"
#include "yolo/core/tensor.hpp"
#include "yolo/detail/engine.hpp"
#include "yolo/detail/image_preprocess.hpp"

namespace yolo::detail
{

[[nodiscard]] std::string provider_name(ExecutionProvider provider);
[[nodiscard]] std::string provider_name_from_options(
    const SessionOptions& options);

[[nodiscard]] bool is_image_like_input(const TensorInfo& input) noexcept;

[[nodiscard]] Result<TensorInfo> select_primary_input(
    const std::vector<TensorInfo>& inputs, std::string_view component);
[[nodiscard]] Result<TensorInfo> select_primary_input(
    const RuntimeEngine& engine, std::string_view component);

[[nodiscard]] Result<TensorInfo> validate_primary_input(
    const TensorInfo& input, std::string_view component,
    std::optional<std::string_view> expected_name = std::nullopt);

[[nodiscard]] Result<std::int64_t> require_positive_dimension(
    const TensorInfo& info, std::size_t index, std::string_view component,
    std::string_view dimension_label);

[[nodiscard]] Result<std::int64_t> require_count(
    std::optional<std::size_t> count, std::string_view component,
    std::string_view count_label);

// The best class of every proposal in a [classes][proposals] score block. As
// the decoders always did, a proposal with no positive score is class 0 with
// score 0.
struct BestClasses
{
    std::vector<float> scores{};
    std::vector<ClassId> ids{};
};
[[nodiscard]] BestClasses best_classes_by_channel(const float* scores,
                                                  std::size_t proposal_count,
                                                  std::size_t class_count);

[[nodiscard]] float intersection_over_union(const RectF& a, const RectF& b);
[[nodiscard]] RectF xywh_to_rect(float cx, float cy, float w, float h);
// Map model-space geometry back to source-image coordinates, clamped to it.
[[nodiscard]] RectF unmap_rect(const RectF& rect,
                               const PreprocessRecord& record);
[[nodiscard]] Point2f unmap_point(const Point2f& point,
                                  const PreprocessRecord& record);
[[nodiscard]] std::optional<std::string> label_for(const ModelSpec& spec,
                                                   ClassId class_id);

// Outcome of preprocessing an image and running the engine on it. `outputs` is
// set on success; `preprocessed` is set once preprocessing succeeded, so a
// failed engine run can still report preprocess metadata.
struct EngineRun
{
    std::optional<PreprocessedImage> preprocessed{};
    std::optional<RawOutputTensors> outputs{};
    Error error{};
};

[[nodiscard]] EngineRun run_engine_on_image(const RuntimeEngine& engine,
                                            const PreprocessPolicy& policy,
                                            const ImageView& image,
                                            std::string_view component);

[[nodiscard]] InferenceMetadata make_common_metadata(
    TaskKind task, const ModelSpec& model, const PreprocessRecord& preprocessed,
    const SessionOptions& session, std::vector<TensorInfo> outputs,
    std::optional<ClassificationScoreSemantics> score_semantics = std::nullopt,
    std::optional<ClassificationScoreSemantics> source_score_semantics =
        std::nullopt);

[[nodiscard]] InferenceMetadata make_task_metadata(
    TaskKind task, const RuntimeEngine& engine,
    const PreprocessedImage& preprocessed, const SessionOptions& session,
    std::optional<ClassificationScoreSemantics> score_semantics = std::nullopt,
    std::optional<ClassificationScoreSemantics> source_score_semantics =
        std::nullopt);

[[nodiscard]] InferenceMetadata make_raw_metadata(
    const ModelSpec& model, const PreprocessedImage& preprocessed,
    const SessionOptions& session, const RawOutputTensors& outputs);

}  // namespace yolo::detail
