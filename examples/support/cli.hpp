#pragma once

#include <iostream>
#include <optional>
#include <string>

#include "yolo/core/error.hpp"
#include "yolo/core/types.hpp"

namespace examples
{

inline int print_error(const yolo::Error& error) {
    std::cerr << "error: " << error.message << '\n';
    if (error.context.has_value()) {
        if (error.context->component.has_value()) {
            std::cerr << "component: " << *error.context->component << '\n';
        }
        if (error.context->input_name.has_value()) {
            std::cerr << "input: " << *error.context->input_name << '\n';
        }
        if (error.context->output_name.has_value()) {
            std::cerr << "output: " << *error.context->output_name << '\n';
        }
        if (error.context->expected.has_value()) {
            std::cerr << "expected: " << *error.context->expected << '\n';
        }
        if (error.context->actual.has_value()) {
            std::cerr << "actual: " << *error.context->actual << '\n';
        }
    }

    return 1;
}

// A class's name, or its ID when the model carries no names.
inline std::string class_name(const std::optional<std::string>& label,
                              yolo::ClassId class_id) {
    return label.value_or("class " + std::to_string(class_id));
}

}  // namespace examples
