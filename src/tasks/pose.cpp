#include "yolo/tasks/pose.hpp"

#include <algorithm>
#include <memory>
#include <string>
#include <utility>

#include "yolo/adapters/ultralytics.hpp"
#include "yolo/detail/engine.hpp"
#include "yolo/detail/image_preprocess.hpp"
#include "yolo/detail/pose_runtime.hpp"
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
using adapters::ultralytics::PoseBindingSpec;
using adapters::ultralytics::PoseKeypointSemantic;

struct PoseTraits
{
    using Interface = PoseEstimator;
    using Output = PoseResult;
    using Options = PoseOptions;
    using DecodeSpec = detail::PoseDecodeSpec;

    static constexpr TaskKind task = TaskKind::pose;
    static constexpr std::string_view component = "pose";
    static constexpr std::string_view display_name = "Pose";

    static Result<DecodeSpec> decode_spec(const AdapterBindingSpec& binding) {
        return detail::pose_decode_spec_from_binding(binding);
    }

    static Result<AdapterBindingSpec> probe(
        const ModelSpec& spec, const detail::SessionDescription& model) {
        return adapters::ultralytics::probe_pose(spec, model.inputs,
                                                 model.outputs);
    }

    static Output finish(const detail::RawOutputTensors& outputs,
                         const DecodeSpec& decode_spec,
                         const PreprocessRecord& record, const Options& options,
                         const ModelSpec& model) {
        auto decoded = detail::decode_poses(outputs, decode_spec,
                                            options.confidence_threshold);
        if (!decoded.ok()) {
            return {.error = std::move(decoded.error)};
        }

        return {.poses = detail::postprocess_poses(std::move(*decoded.value),
                                                   record, options, model)};
    }
};

using RuntimePoseEstimator = detail::TaskRuntime<PoseTraits>;

}  // namespace

namespace detail
{

Result<PoseDecodeSpec> pose_decode_spec_from_binding(
    const adapters::ultralytics::AdapterBindingSpec& binding) {
    if (!binding.pose.has_value()) {
        return {.error =
                    make_error(ErrorCode::invalid_state,
                               "Pose runtime requires a pose binding spec.",
                               ErrorContext{.component = std::string{"pose"}})};
    }

    if (binding.outputs.empty()) {
        return {.error = make_error(
                    ErrorCode::invalid_state,
                    "Pose runtime requires at least one bound output.",
                    ErrorContext{.component = std::string{"pose"}})};
    }

    const PoseBindingSpec& pose = *binding.pose;
    const DetectionLayout layout = pose.layout;

    std::size_t output_index = binding.outputs.front().index;
    for (const auto& output : binding.outputs) {
        if (output.role == OutputRole::predictions) {
            output_index = output.index;
            break;
        }
    }

    return {.value =
                PoseDecodeSpec{
                    .output_index = output_index,
                    .layout = layout,
                    .proposal_count = pose.proposal_count,
                    .class_count = pose.class_count,
                    .keypoint_count = pose.keypoint_count,
                    .keypoint_dimension = pose.keypoint_dimension,
                    .keypoint_semantic = pose.keypoint_semantic,
                },
            .error = {}};
}

Result<std::vector<PoseCandidate>> decode_poses(const RawOutputTensors& outputs,
                                                const PoseDecodeSpec& spec,
                                                float min_score) {
    if (spec.output_index >= outputs.size()) {
        return {.error = make_error(
                    ErrorCode::shape_mismatch,
                    "Pose binding points to a missing output tensor.",
                    ErrorContext{
                        .component = std::string{"pose_decoder"},
                        .expected = std::to_string(spec.output_index + 1) +
                                    " output tensors",
                        .actual =
                            std::to_string(outputs.size()) + " output tensors",
                    })};
    }

    const auto float_values_result =
        float_tensor_view(outputs[spec.output_index], "pose_decoder");
    if (!float_values_result.ok()) {
        return {.error = float_values_result.error};
    }

    const std::size_t keypoint_values =
        spec.keypoint_count * spec.keypoint_dimension;
    const std::size_t stride = 4 + spec.class_count + keypoint_values;
    const std::span<const float> values = *float_values_result.value;
    std::vector<PoseCandidate> candidates{};
    candidates.reserve(spec.proposal_count);

    if (spec.layout == DetectionLayout::xywh_class_scores_last) {
        if (values.size() < spec.proposal_count * stride) {
            return {
                .error = make_error(
                    ErrorCode::shape_mismatch,
                    "Pose output tensor payload is smaller than its decoded "
                    "shape.",
                    ErrorContext{
                        .component = std::string{"pose_decoder"},
                        .output_name = outputs[spec.output_index].info.name,
                        .expected =
                            std::to_string(spec.proposal_count * stride),
                        .actual = std::to_string(values.size()),
                    })};
        }

        for (std::size_t i = 0; i < spec.proposal_count; ++i) {
            const float* row = values.data() + i * stride;
            const float* class_begin = row + 4;
            const float* class_end = class_begin + spec.class_count;
            const auto class_it = std::max_element(class_begin, class_end);
            const float best_score = class_it == class_end ? 0.0F : *class_it;
            const ClassId class_id = class_it == class_end
                                         ? 0U
                                         : static_cast<ClassId>(std::distance(
                                               class_begin, class_it));
            if (best_score < min_score) {
                continue;
            }

            std::vector<PoseKeypoint> keypoints{};
            keypoints.reserve(spec.keypoint_count);
            const float* keypoint_base = row + 4 + spec.class_count;
            for (std::size_t k = 0; k < spec.keypoint_count; ++k) {
                const float* kp = keypoint_base + k * spec.keypoint_dimension;
                const float kp_score =
                    spec.keypoint_dimension >= 3 ? kp[2] : 1.0F;
                keypoints.push_back(PoseKeypoint{
                    .score = kp_score,
                    .visible = spec.keypoint_semantic ==
                                       PoseKeypointSemantic::xyvisibility
                                   ? kp_score > 0.5F
                                   : kp_score > 0.0F,
                    .point = Point2f{.x = kp[0], .y = kp[1]},
                });
            }

            candidates.push_back(PoseCandidate{
                .bbox = xywh_to_rect(row[0], row[1], row[2], row[3]),
                .score = best_score,
                .class_id = class_id,
                .keypoints = std::move(keypoints),
            });
        }
    }
    else if (spec.layout == DetectionLayout::xywh_class_scores_first) {
        const std::size_t proposal_stride = spec.proposal_count;
        const std::size_t required_values = proposal_stride * stride;
        if (values.size() < required_values) {
            return {
                .error = make_error(
                    ErrorCode::shape_mismatch,
                    "Pose output tensor payload is smaller than its decoded "
                    "shape.",
                    ErrorContext{
                        .component = std::string{"pose_decoder"},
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

            std::vector<PoseKeypoint> keypoints{};
            keypoints.reserve(spec.keypoint_count);
            const std::size_t keypoint_base_channel = 4 + spec.class_count;
            for (std::size_t k = 0; k < spec.keypoint_count; ++k) {
                const std::size_t kp_channel =
                    keypoint_base_channel + k * spec.keypoint_dimension;
                const float kp_x = values[proposal_stride * kp_channel + i];
                const float kp_y =
                    values[proposal_stride * (kp_channel + 1) + i];
                const float kp_score =
                    spec.keypoint_dimension >= 3
                        ? values[proposal_stride * (kp_channel + 2) + i]
                        : 1.0F;
                keypoints.push_back(PoseKeypoint{
                    .score = kp_score,
                    .visible = spec.keypoint_semantic ==
                                       PoseKeypointSemantic::xyvisibility
                                   ? kp_score > 0.5F
                                   : kp_score > 0.0F,
                    .point = Point2f{.x = kp_x, .y = kp_y},
                });
            }

            candidates.push_back(PoseCandidate{
                .bbox = xywh_to_rect(values[i], values[proposal_stride + i],
                                     values[proposal_stride * 2 + i],
                                     values[proposal_stride * 3 + i]),
                .score = best_score,
                .class_id = class_id,
                .keypoints = std::move(keypoints),
            });
        }
    }
    else {
        return {.error = make_error(
                    ErrorCode::unsupported_model,
                    "Pose runtime does not support external-NMS export layout.",
                    ErrorContext{.component = std::string{"pose_decoder"}})};
    }

    return {.value = std::move(candidates), .error = {}};
}

std::vector<PoseDetection> postprocess_poses(
    std::vector<PoseCandidate> candidates, const PreprocessRecord& record,
    const PoseOptions& options, const ModelSpec& spec) {
    candidates.erase(
        std::remove_if(candidates.begin(), candidates.end(),
                       [&](const PoseCandidate& candidate) {
                           return candidate.score <
                                      options.confidence_threshold ||
                                  candidate.bbox.width <= 0.0F ||
                                  candidate.bbox.height <= 0.0F;
                       }),
        candidates.end());

    std::sort(candidates.begin(), candidates.end(),
              [](const PoseCandidate& lhs, const PoseCandidate& rhs) {
                  return lhs.score > rhs.score;
              });

    std::vector<PoseDetection> poses{};
    poses.reserve(std::min(options.max_detections, candidates.size()));
    std::vector<bool> suppressed(candidates.size(), false);
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (suppressed[i]) {
            continue;
        }

        std::vector<PoseKeypoint> keypoints{};
        keypoints.reserve(candidates[i].keypoints.size());
        for (const auto& keypoint : candidates[i].keypoints) {
            keypoints.push_back(PoseKeypoint{
                .score = keypoint.score,
                .visible = keypoint.visible,
                .point = unmap_point(keypoint.point, record),
            });
        }

        poses.push_back(PoseDetection{
            .bbox = unmap_rect(candidates[i].bbox, record),
            .score = candidates[i].score,
            .class_id = candidates[i].class_id,
            .label = label_for(spec, candidates[i].class_id),
            .keypoints = std::move(keypoints),
        });
        if (poses.size() >= options.max_detections) {
            break;
        }

        for (std::size_t j = i + 1; j < candidates.size(); ++j) {
            if (suppressed[j]) {
                continue;
            }

            if (intersection_over_union(candidates[i].bbox,
                                        candidates[j].bbox) >=
                options.nms_iou_threshold) {
                suppressed[j] = true;
            }
        }
    }

    return poses;
}

std::unique_ptr<PoseEstimator> create_pose_estimator_with_engine(
    AdapterBindingSpec binding, SessionOptions session, PoseOptions options,
    std::shared_ptr<RuntimeEngine> engine) {
    return RuntimePoseEstimator::create_with_engine(
        std::move(binding), std::move(session), std::move(options),
        std::move(engine));
}

}  // namespace detail

std::unique_ptr<PoseEstimator> create_pose_estimator(ModelSpec spec,
                                                     SessionOptions session,
                                                     PoseOptions options) {
    return RuntimePoseEstimator::create(std::move(spec), std::move(session),
                                        std::move(options));
}

}  // namespace yolo
