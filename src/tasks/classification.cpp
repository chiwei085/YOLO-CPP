#include "yolo/tasks/classification.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "yolo/adapters/ultralytics.hpp"
#include "yolo/detail/classification_runtime.hpp"
#include "yolo/detail/engine.hpp"
#include "yolo/detail/image_preprocess.hpp"
#include "yolo/detail/task_runtime.hpp"
#include "yolo/detail/task_runtime_utils.hpp"

namespace yolo
{
namespace
{
using adapters::ultralytics::AdapterBindingSpec;
using adapters::ultralytics::ClassificationBindingSpec;
using adapters::ultralytics::ClassificationScoreKind;
using adapters::ultralytics::OutputRole;

void softmax_in_place(std::vector<float>& values) {
    if (values.empty()) {
        return;
    }

    const float max_value = *std::max_element(values.begin(), values.end());
    float sum = 0.0F;
    for (float& value : values) {
        value = std::exp(value - max_value);
        sum += value;
    }

    if (sum <= 0.0F) {
        return;
    }

    for (float& value : values) {
        value /= sum;
    }
}

InferenceMetadata make_metadata(const detail::RuntimeEngine& engine,
                                const detail::PreprocessedImage& preprocessed,
                                const SessionOptions& session,
                                const detail::ClassificationDecodeSpec& decode_spec) {
    ClassificationScoreSemantics source_semantics =
        ClassificationScoreSemantics::unknown;
    if (decode_spec.score_kind == ClassificationScoreKind::logits) {
        source_semantics = ClassificationScoreSemantics::logits;
    }
    else if (decode_spec.score_kind == ClassificationScoreKind::probabilities) {
        source_semantics = ClassificationScoreSemantics::probabilities;
    }

    return detail::make_task_metadata(
        TaskKind::classify, engine, preprocessed, session,
        ClassificationScoreSemantics::probabilities, source_semantics);
}

struct ClassificationTraits
{
    using Interface = Classifier;
    using Output = ClassificationResult;
    using Options = ClassificationOptions;
    using DecodeSpec = detail::ClassificationDecodeSpec;

    static constexpr TaskKind task = TaskKind::classify;
    static constexpr std::string_view component = "classification";
    static constexpr std::string_view display_name = "Classification";

    static Result<DecodeSpec> decode_spec(const AdapterBindingSpec& binding) {
        return detail::classification_decode_spec_from_binding(binding);
    }

    static Result<AdapterBindingSpec> probe(
        const ModelSpec& spec, const detail::SessionDescription& model) {
        return adapters::ultralytics::probe_classification(spec, model.inputs,
                                                           model.outputs);
    }

    static InferenceMetadata metadata(
        const detail::RuntimeEngine& engine,
        const detail::PreprocessedImage& preprocessed,
        const SessionOptions& session, const DecodeSpec& decode_spec) {
        return make_metadata(engine, preprocessed, session, decode_spec);
    }

    static Output finish(const detail::RawOutputTensors& outputs,
                         const DecodeSpec& decode_spec, const PreprocessRecord&,
                         const Options& options, const ModelSpec& model) {
        auto scores =
            detail::decode_classification_scores(outputs, decode_spec);
        if (!scores.ok()) {
            return {.error = std::move(scores.error)};
        }

        return {.classes = detail::postprocess_classification(*scores.value,
                                                              options, model),
                .scores = std::move(*scores.value)};
    }
};

using RuntimeClassifier = detail::TaskRuntime<ClassificationTraits>;

}  // namespace

namespace detail
{

Result<ClassificationDecodeSpec> classification_decode_spec_from_binding(
    const AdapterBindingSpec& binding) {
    if (!binding.classification.has_value()) {
        return {.error = make_error(
                    ErrorCode::invalid_state,
                    "Classification runtime requires a classification binding "
                    "spec.",
                    ErrorContext{
                        .component = std::string{"classification"}})};
    }

    if (binding.outputs.empty()) {
        return {.error = make_error(
                    ErrorCode::invalid_state,
                    "Classification runtime requires at least one bound "
                    "output.",
                    ErrorContext{
                        .component = std::string{"classification"}})};
    }

    std::size_t output_index = binding.outputs.front().index;
    for (const auto& output : binding.outputs) {
        if (output.role == OutputRole::predictions) {
            output_index = output.index;
            break;
        }
    }

    const ClassificationBindingSpec& classification = *binding.classification;
    return {.value = ClassificationDecodeSpec{
                .output_index = output_index,
                .class_count = classification.class_count,
                .score_kind = classification.score_kind,
            },
            .error = {}};
}

Result<std::vector<float>> decode_classification_scores(
    const detail::RawOutputTensors& outputs,
    const ClassificationDecodeSpec& decode_spec) {
    if (decode_spec.output_index >= outputs.size()) {
        return {
            .error = make_error(
                ErrorCode::shape_mismatch,
                "Classification binding points to a missing output tensor.",
                ErrorContext{
                    .component = std::string{"classification_decoder"},
                    .expected =
                        std::to_string(decode_spec.output_index + 1) +
                        " output tensors",
                    .actual = std::to_string(outputs.size()) +
                              " output tensors",
                })};
    }

    const auto values_result = detail::float_tensor_view(
        outputs[decode_spec.output_index], "classification_decoder");
    if (!values_result.ok()) {
        return {.error = values_result.error};
    }

    const TensorInfo& info = outputs[decode_spec.output_index].info;
    if (decode_spec.class_count > values_result.value->size()) {
        return {.error = make_error(
                    ErrorCode::shape_mismatch,
                    "Classification output shape exceeds tensor payload.",
                    ErrorContext{
                        .component = std::string{"classification_decoder"},
                        .output_name = info.name,
                        .expected = std::to_string(decode_spec.class_count),
                        .actual =
                            std::to_string(values_result.value->size()),
                    })};
    }

    std::vector<float> scores(values_result.value->begin(),
                              values_result.value->begin() +
                                  decode_spec.class_count);
    // Ultralytics classification exports end in a softmax, so an output whose
    // name says nothing is checked: values that already form a distribution
    // are left alone, anything else is treated as logits.
    bool normalized =
        decode_spec.score_kind == ClassificationScoreKind::probabilities;
    if (decode_spec.score_kind == ClassificationScoreKind::unknown) {
        float sum = 0.0F;
        normalized = true;
        for (const float score : scores) {
            normalized = normalized && score >= 0.0F && score <= 1.0F;
            sum += score;
        }
        normalized = normalized && std::abs(sum - 1.0F) < 1e-3F;
    }
    if (!normalized) {
        softmax_in_place(scores);
    }

    return {
        .value = std::move(scores),
        .error = {}};
}

std::vector<Classification> postprocess_classification(
    const std::vector<float>& scores, const ClassificationOptions& options,
    const ModelSpec& spec) {
    std::vector<std::size_t> indices(scores.size());
    for (std::size_t i = 0; i < indices.size(); ++i) {
        indices[i] = i;
    }

    const std::size_t top_k = std::min(options.top_k, indices.size());
    std::partial_sort(indices.begin(), indices.begin() + top_k, indices.end(),
                      [&](std::size_t lhs, std::size_t rhs) {
                          return scores[lhs] > scores[rhs];
                      });

    std::vector<Classification> classes{};
    classes.reserve(top_k);
    for (std::size_t i = 0; i < top_k; ++i) {
        classes.push_back(Classification{
            .class_id = static_cast<ClassId>(indices[i]),
            .score = scores[indices[i]],
            .label = label_for(spec, static_cast<ClassId>(indices[i])),
        });
    }

    return classes;
}

}  // namespace detail

std::unique_ptr<Classifier> create_classifier(ModelSpec spec,
                                              SessionOptions session,
                                              ClassificationOptions options) {
    return RuntimeClassifier::create(std::move(spec), std::move(session),
                                     std::move(options));
}

namespace detail
{

std::unique_ptr<Classifier> create_classifier_with_engine(
    AdapterBindingSpec binding, SessionOptions session,
    ClassificationOptions options,
    std::shared_ptr<RuntimeEngine> engine) {
    return RuntimeClassifier::create_with_engine(
        std::move(binding), std::move(session), std::move(options),
        std::move(engine));
}

}  // namespace detail

}  // namespace yolo
