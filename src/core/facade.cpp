#include "yolo/facade.hpp"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "yolo/detail/engine.hpp"
#include "yolo/detail/image_preprocess.hpp"
#include "yolo/detail/pipeline_info_utils.hpp"
#include "yolo/detail/task_factory.hpp"
#include "yolo/detail/task_runtime_utils.hpp"

namespace yolo
{
namespace
{

// The Pipeline method that runs a task, for error messages.
std::string_view method_for(TaskKind task) {
    switch (task) {
        case TaskKind::detect:
            return "detect()";
        case TaskKind::classify:
            return "classify()";
        case TaskKind::seg:
            return "segment()";
        case TaskKind::pose:
            return "estimate_pose()";
        case TaskKind::obb:
            return "detect_obb()";
    }

    return "run()";
}

Error unsupported_task_error(TaskKind requested, TaskKind actual,
                             std::string_view component) {
    return make_error(ErrorCode::unsupported_task,
                      "This pipeline's model does not support " +
                          std::string{method_for(requested)} + "; call " +
                          std::string{method_for(actual)} +
                          " or run() instead.",
                      ErrorContext{
                          .component = std::string{component},
                          .expected = std::string{method_for(requested)},
                          .actual = std::string{method_for(actual)},
                      });
}

std::vector<TaskKind> probe_order(TaskKind hint) {
    if (hint == TaskKind::detect) {
        return {TaskKind::detect, TaskKind::seg, TaskKind::classify};
    }
    if (hint == TaskKind::classify) {
        return {TaskKind::classify, TaskKind::detect, TaskKind::seg};
    }
    if (hint == TaskKind::seg) {
        return {TaskKind::seg};
    }
    if (hint == TaskKind::pose) {
        return {TaskKind::pose};
    }
    if (hint == TaskKind::obb) {
        return {TaskKind::obb};
    }

    return {TaskKind::seg, TaskKind::classify, TaskKind::detect};
}

Result<adapters::ultralytics::AdapterBindingSpec> probe_ultralytics_binding(
    const ModelSpec& spec, const detail::SessionDescription& model) {
    Error last_error =
        make_error(ErrorCode::unsupported_model,
                   "No supported adapter recognized this model.",
                   ErrorContext{.component = std::string{"pipeline_probe"}});

    // The task the export says it is comes first, then the caller's hint.
    std::vector<TaskKind> candidates = probe_order(spec.task);
    if (model.task.has_value()) {
        candidates.insert(candidates.begin(), *model.task);
    }

    for (const TaskKind candidate : candidates) {
        Result<adapters::ultralytics::AdapterBindingSpec> result{};
        if (candidate == TaskKind::detect) {
            result = adapters::ultralytics::probe_detection(spec, model.inputs,
                                                            model.outputs);
        }
        else if (candidate == TaskKind::classify) {
            result = adapters::ultralytics::probe_classification(
                spec, model.inputs, model.outputs);
        }
        else if (candidate == TaskKind::seg) {
            result = adapters::ultralytics::probe_segmentation(
                spec, model.inputs, model.outputs);
        }
        else if (candidate == TaskKind::pose) {
            result = adapters::ultralytics::probe_pose(spec, model.inputs,
                                                       model.outputs);
        }
        else if (candidate == TaskKind::obb) {
            result = adapters::ultralytics::probe_obb(spec, model.inputs,
                                                      model.outputs);
        }
        else {
            result.error = make_error(
                ErrorCode::unsupported_task,
                "The requested auto-binding task is not supported yet.",
                ErrorContext{.component = std::string{"pipeline_probe"}});
        }

        if (result.ok()) {
            return result;
        }

        last_error = std::move(result.error);
    }

    return {.error = std::move(last_error)};
}

std::vector<RawOutputTensor> to_public_raw_outputs(
    const detail::RawOutputTensors& outputs) {
    std::vector<RawOutputTensor> public_outputs{};
    public_outputs.reserve(outputs.size());
    for (const auto& output : outputs) {
        public_outputs.push_back(
            RawOutputTensor{.info = output.info, .storage = output.storage});
    }

    return public_outputs;
}

class BoundPipeline final : public Pipeline
{
public:
    using Runner = std::function<InferenceResult(const ImageView&)>;

    BoundPipeline(PipelineInfo info, SessionOptions session,
                  std::shared_ptr<detail::RuntimeEngine> raw_engine,
                  Runner runner)
        : info_(std::move(info)),
          session_(std::move(session)),
          raw_engine_(std::move(raw_engine)),
          runner_(std::move(runner)) {}

    const PipelineInfo& info() const noexcept override { return info_; }

    InferenceResult run(const ImageView& image) const override {
        if (!runner_) {
            return DetectionResult{
                .detections = {},
                .metadata = InferenceMetadata{.task = info_.model.task},
                .error = unsupported_task_error(
                    info_.model.task, info_.model.task, "pipeline_run"),
            };
        }

        return runner_(image);
    }

    RawInferenceResult run_raw(const ImageView& image) const override {
        if (!raw_engine_) {
            return RawInferenceResult{
                .outputs = {},
                .metadata = InferenceMetadata{.task = info_.model.task},
                .error = make_error(
                    ErrorCode::invalid_state,
                    "Pipeline raw inference is missing a runtime engine.",
                    ErrorContext{.component = std::string{"pipeline_raw"}}),
            };
        }

        if (!info_.preprocess.has_value() || info_.inputs.empty()) {
            return RawInferenceResult{
                .outputs = {},
                .metadata = InferenceMetadata{.task = info_.model.task},
                .error = make_error(
                    ErrorCode::invalid_state,
                    "Pipeline raw inference metadata is incomplete.",
                    ErrorContext{
                        .component = std::string{"pipeline_raw"},
                        .expected =
                            std::string{
                                "preprocess policy and at least one input"},
                    }),
            };
        }

        auto preprocess_result = detail::preprocess_image(
            image, *info_.preprocess, info_.inputs.front().name);
        if (!preprocess_result.ok()) {
            return RawInferenceResult{
                .outputs = {},
                .metadata = InferenceMetadata{.task = info_.model.task},
                .error = preprocess_result.error,
            };
        }

        detail::RawInputTensor input{
            .info = preprocess_result.value->tensor.info,
            .bytes = preprocess_result.value->tensor.bytes(),
        };
        auto outputs_result = raw_engine_->run(input);
        if (!outputs_result.ok()) {
            return RawInferenceResult{
                .outputs = {},
                .metadata = detail::make_raw_metadata(
                    info_.model, *preprocess_result.value, session_, {}),
                .error = outputs_result.error,
            };
        }

        return RawInferenceResult{
            .outputs = to_public_raw_outputs(*outputs_result.value),
            .metadata =
                detail::make_raw_metadata(info_.model, *preprocess_result.value,
                                          session_, *outputs_result.value),
            .error = {},
        };
    }

    DetectionResult detect(const ImageView& image) const override {
        return run_as<DetectionResult>(image, TaskKind::detect,
                                       "pipeline_detect");
    }

    ClassificationResult classify(const ImageView& image) const override {
        return run_as<ClassificationResult>(image, TaskKind::classify,
                                            "pipeline_classify");
    }

    SegmentationResult segment(const ImageView& image) const override {
        return run_as<SegmentationResult>(image, TaskKind::seg,
                                          "pipeline_segment");
    }

    PoseResult estimate_pose(const ImageView& image) const override {
        return run_as<PoseResult>(image, TaskKind::pose, "pipeline_pose");
    }

    ObbResult detect_obb(const ImageView& image) const override {
        return run_as<ObbResult>(image, TaskKind::obb, "pipeline_obb");
    }

private:
    // The typed entry points: the bound task's result, or an error when the
    // pipeline is bound to another task.
    template <typename TaskResult>
    TaskResult run_as(const ImageView& image, TaskKind task,
                      std::string_view component) const {
        if (!runner_ || info_.model.task != task) {
            TaskResult result{};
            result.metadata = InferenceMetadata{.task = task};
            result.error =
                unsupported_task_error(task, info_.model.task, component);
            return result;
        }

        return std::get<TaskResult>(runner_(image));
    }

private:
    PipelineInfo info_{};
    SessionOptions session_{};
    std::shared_ptr<detail::RuntimeEngine> raw_engine_{};
    Runner runner_{};
};

}  // namespace

Result<std::unique_ptr<Pipeline>> Pipeline::create(ModelSpec spec,
                                                   SessionOptions session,
                                                   PipelineOptions options) {
    return create_pipeline(std::move(spec), std::move(session),
                           std::move(options));
}

Result<std::unique_ptr<Pipeline>> create_pipeline(ModelSpec spec,
                                                  SessionOptions session,
                                                  PipelineOptions options) {
    // The model is loaded once, however many adapters are tried on it.
    auto loaded = detail::OnnxSession::create(spec, session);
    if (!loaded.ok()) {
        return {.error = loaded.error};
    }

    if (spec.labels.empty()) {
        spec.labels = (*loaded.value)->description().labels;
    }

    const auto probe_result =
        probe_ultralytics_binding(spec, (*loaded.value)->description());
    if (!probe_result.ok()) {
        Error error = probe_result.error;
        error.message +=
            " Expected an Ultralytics ONNX export: yolo export "
            "model=<weights>.pt format=onnx";
        return {.error = std::move(error)};
    }

    const auto& binding = *probe_result.value;
    auto shared_engine = std::make_shared<detail::RuntimeEngine>(
        binding.model, std::move(*loaded.value));

    PipelineInfo info =
        detail::make_pipeline_info(binding, shared_engine->description());

    // One type-erased runner for whichever task the model is bound to.
    const auto bind = [](auto task_runtime) -> BoundPipeline::Runner {
        return [runtime = std::shared_ptr(std::move(task_runtime))](
                   const ImageView& image) -> InferenceResult {
            return runtime->run(image);
        };
    };

    BoundPipeline::Runner runner{};
    switch (binding.model.task) {
        case TaskKind::detect:
            runner = bind(detail::create_detector_with_engine(
                binding, session, options.detection, shared_engine));
            break;
        case TaskKind::classify:
            runner = bind(detail::create_classifier_with_engine(
                binding, session, options.classification, shared_engine));
            break;
        case TaskKind::seg:
            runner = bind(detail::create_segmenter_with_engine(
                binding, session, options.segmentation, shared_engine));
            break;
        case TaskKind::pose:
            runner = bind(detail::create_pose_estimator_with_engine(
                binding, session, options.pose, shared_engine));
            break;
        case TaskKind::obb:
            runner = bind(detail::create_obb_detector_with_engine(
                binding, session, options.obb, shared_engine));
            break;
    }

    return {
        .value = std::unique_ptr<Pipeline>(
            new BoundPipeline(std::move(info), std::move(session),
                              std::move(shared_engine), std::move(runner))),
        .error = {},
    };
}

}  // namespace yolo
