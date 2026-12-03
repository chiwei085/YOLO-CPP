#include "yolo/tasks/detection.hpp"

#include <memory>
#include <utility>

#include "yolo/adapters/ultralytics.hpp"
#include "yolo/detail/detection_runtime.hpp"
#include "yolo/detail/engine.hpp"
#include "yolo/detail/image_preprocess.hpp"
#include "yolo/detail/task_runtime.hpp"
#include "yolo/detail/task_runtime_utils.hpp"

namespace yolo
{
namespace
{
using adapters::ultralytics::AdapterBindingSpec;
struct DetectionTraits
{
    using Interface = Detector;
    using Output = DetectionResult;
    using Options = DetectionOptions;
    using DecodeSpec = detail::DetectionDecodeSpec;

    static constexpr TaskKind task = TaskKind::detect;
    static constexpr std::string_view component = "detection";
    static constexpr std::string_view display_name = "Detection";

    static Result<DecodeSpec> decode_spec(const AdapterBindingSpec& binding) {
        return detail::detection_decode_spec_from_binding(binding);
    }

    static Result<AdapterBindingSpec> probe(
        const ModelSpec& spec, const detail::SessionDescription& model) {
        return adapters::ultralytics::probe_detection(spec, model.inputs,
                                                      model.outputs);
    }

    static Output finish(const detail::RawOutputTensors& outputs,
                         const DecodeSpec& decode_spec,
                         const PreprocessRecord& record, const Options& options,
                         const ModelSpec& model) {
        auto decoded = detail::decode_detections(outputs, decode_spec);
        if (!decoded.ok()) {
            return {.error = std::move(decoded.error)};
        }

        return {.detections = detail::postprocess_detections(
                    std::move(*decoded.value), record, options, model)};
    }
};

using RuntimeDetector = detail::TaskRuntime<DetectionTraits>;

}  // namespace

std::unique_ptr<Detector> create_detector(ModelSpec spec,
                                          SessionOptions session,
                                          DetectionOptions options) {
    return RuntimeDetector::create(std::move(spec), std::move(session),
                                   std::move(options));
}

namespace detail
{

std::unique_ptr<Detector> create_detector_with_engine(
    AdapterBindingSpec binding, SessionOptions session, DetectionOptions options,
    std::shared_ptr<RuntimeEngine> engine) {
    return RuntimeDetector::create_with_engine(
        std::move(binding), std::move(session), std::move(options),
        std::move(engine));
}

}  // namespace detail

}  // namespace yolo
