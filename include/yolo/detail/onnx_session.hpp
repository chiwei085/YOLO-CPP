#pragma once

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "yolo/core/error.hpp"
#include "yolo/core/model_spec.hpp"
#include "yolo/core/session_options.hpp"
#include "yolo/detail/tensor_utils.hpp"

namespace yolo::detail
{

struct SessionDescription
{
    std::vector<TensorInfo> inputs{};
    std::vector<TensorInfo> outputs{};
    // What an Ultralytics export records about itself, when present.
    std::optional<TaskKind> task{};
    std::vector<std::string> labels{};
};

// Class names from an Ultralytics export's `names` metadata, the repr of a
// Python dict: {0: 'person', 1: 'bicycle'}. Empty when it cannot be read.
[[nodiscard]] std::vector<std::string> parse_class_names(
    std::string_view names);

class OnnxSession
{
public:
    virtual ~OnnxSession() = default;

    [[nodiscard]] virtual const SessionDescription& description()
        const noexcept = 0;
    [[nodiscard]] virtual Result<RawOutputTensors> run(
        const RawInputTensor& input) const = 0;

    [[nodiscard]] static Result<std::unique_ptr<OnnxSession>> create(
        const ModelSpec& spec, const SessionOptions& session_options);
};

}  // namespace yolo::detail
