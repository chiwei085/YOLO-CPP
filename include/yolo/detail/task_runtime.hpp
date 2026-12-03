#pragma once

#include <memory>
#include <string>
#include <utility>

#include "yolo/adapters/ultralytics.hpp"
#include "yolo/core/error.hpp"
#include "yolo/core/image.hpp"
#include "yolo/core/model_spec.hpp"
#include "yolo/core/session_options.hpp"
#include "yolo/detail/engine.hpp"
#include "yolo/detail/image_preprocess.hpp"
#include "yolo/detail/task_runtime_utils.hpp"

namespace yolo::detail
{

// The runtime every task shares: bind a model, then per image preprocess, run
// the engine, and hand the raw outputs to the task. `Traits` supplies what
// differs between tasks:
//
//   Interface, Output, Options, DecodeSpec   types
//   task, component, display_name            constants
//   decode_spec(binding)                     Result<DecodeSpec>
//   probe(spec, session_description)         Result<AdapterBindingSpec>
//   finish(outputs, decode_spec, record, options, model)
//       decode and postprocess into an Output; sets `.error` on failure
//   metadata(engine, preprocessed, session, decode_spec)   optional override
template <typename Traits>
class TaskRuntime final : public Traits::Interface
{
public:
    using Interface = typename Traits::Interface;
    using Output = typename Traits::Output;
    using Options = typename Traits::Options;

    TaskRuntime(adapters::ultralytics::AdapterBindingSpec binding,
                SessionOptions session, Options options,
                std::shared_ptr<RuntimeEngine> engine)
        : binding_(std::move(binding)),
          spec_(binding_.model),
          session_(std::move(session)),
          options_(std::move(options)),
          engine_(std::move(engine)) {
        if (!engine_) {
            init_error_ = make_error(
                ErrorCode::invalid_state,
                std::string{Traits::display_name} +
                    " runtime requires a valid shared engine.",
                ErrorContext{.component = std::string{Traits::component}});
            return;
        }

        if constexpr (requires {
                          options_.confidence_threshold;
                          options_.nms_iou_threshold;
                      }) {
            // Written so that NaN fails too.
            const auto in_unit_range = [](float value) {
                return value >= 0.0F && value <= 1.0F;
            };
            if (!in_unit_range(options_.confidence_threshold) ||
                !in_unit_range(options_.nms_iou_threshold)) {
                init_error_ = make_error(
                    ErrorCode::invalid_argument,
                    std::string{Traits::display_name} +
                        " confidence and NMS IoU thresholds must be within "
                        "[0, 1].",
                    ErrorContext{.component = std::string{Traits::component}});
                return;
            }
        }

        auto decode_spec_result = Traits::decode_spec(binding_);
        if (!decode_spec_result.ok()) {
            init_error_ = std::move(decode_spec_result.error);
            return;
        }

        decode_spec_ = *decode_spec_result.value;
    }

    TaskRuntime(ModelSpec spec, SessionOptions session, Options options,
                Error init_error)
        : spec_(std::move(spec)),
          session_(std::move(session)),
          options_(std::move(options)),
          init_error_(std::move(init_error)) {}

    // Probe the model and load it. A failure is kept and reported by run().
    static std::unique_ptr<Interface> create(ModelSpec spec,
                                             SessionOptions session,
                                             Options options) {
        spec.task = Traits::task;
        // The model is loaded once: the session that is probed is the one
        // that runs.
        auto loaded = OnnxSession::create(spec, session);
        if (!loaded.ok()) {
            return std::make_unique<TaskRuntime>(
                std::move(spec), std::move(session), std::move(options),
                std::move(loaded.error));
        }

        if (spec.labels.empty()) {
            spec.labels = (*loaded.value)->description().labels;
        }

        auto binding_result =
            Traits::probe(spec, (*loaded.value)->description());
        if (!binding_result.ok()) {
            return std::make_unique<TaskRuntime>(
                std::move(spec), std::move(session), std::move(options),
                std::move(binding_result.error));
        }

        auto engine = std::make_shared<RuntimeEngine>(
            binding_result.value->model, std::move(*loaded.value));
        return std::make_unique<TaskRuntime>(
            std::move(*binding_result.value), std::move(session),
            std::move(options), std::move(engine));
    }

    static std::unique_ptr<Interface> create_with_engine(
        adapters::ultralytics::AdapterBindingSpec binding,
        SessionOptions session, Options options,
        std::shared_ptr<RuntimeEngine> engine) {
        binding.model.task = Traits::task;
        return std::make_unique<TaskRuntime>(
            std::move(binding), std::move(session), std::move(options),
            std::move(engine));
    }

    const ModelSpec& model() const noexcept override { return spec_; }

    Output run(const ImageView& image) const override {
        if (!init_error_.ok()) {
            return failure(InferenceMetadata{.task = Traits::task},
                           init_error_);
        }

        EngineRun ran = run_engine_on_image(*engine_, binding_.preprocess,
                                            image, Traits::component);
        if (!ran.preprocessed.has_value()) {
            return failure(InferenceMetadata{.task = Traits::task},
                           std::move(ran.error));
        }
        if (!ran.outputs.has_value()) {
            return failure(metadata(*ran.preprocessed), std::move(ran.error));
        }

        Output output =
            Traits::finish(*ran.outputs, decode_spec_, ran.preprocessed->record,
                           options_, spec_);
        output.metadata = metadata(*ran.preprocessed);
        return output;
    }

private:
    static Output failure(InferenceMetadata metadata, Error error) {
        Output output{};
        output.metadata = std::move(metadata);
        output.error = std::move(error);
        return output;
    }

    InferenceMetadata metadata(const PreprocessedImage& preprocessed) const {
        if constexpr (requires {
                          Traits::metadata(*engine_, preprocessed, session_,
                                           decode_spec_);
                      }) {
            return Traits::metadata(*engine_, preprocessed, session_,
                                    decode_spec_);
        }
        else {
            return make_task_metadata(Traits::task, *engine_, preprocessed,
                                      session_);
        }
    }

    adapters::ultralytics::AdapterBindingSpec binding_{};
    ModelSpec spec_{};
    SessionOptions session_{};
    Options options_{};
    std::shared_ptr<RuntimeEngine> engine_{};
    typename Traits::DecodeSpec decode_spec_{};
    Error init_error_{};
};

}  // namespace yolo::detail
