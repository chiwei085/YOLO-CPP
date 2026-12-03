#pragma once

// JSON output helpers shared by the parity and debug dump tools.

#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

#include "yolo/core/types.hpp"

namespace tools
{

inline std::string escape_json(std::string_view value) {
    std::string escaped{};
    escaped.reserve(value.size() + 8);
    for (const char ch : value) {
        switch (ch) {
            case '\\':
                escaped += "\\\\";
                break;
            case '"':
                escaped += "\\\"";
                break;
            case '\n':
                escaped += "\\n";
                break;
            default:
                escaped.push_back(ch);
                break;
        }
    }

    return escaped;
}

inline void write_float_list(std::ostream& stream,
                             const std::vector<float>& values) {
    stream << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            stream << ',';
        }
        stream << values[i];
    }
    stream << ']';
}

inline void write_int_list(std::ostream& stream,
                           const std::vector<int>& values) {
    stream << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            stream << ',';
        }
        stream << values[i];
    }
    stream << ']';
}

inline void write_padding(std::ostream& stream,
                          const yolo::Padding2i& padding) {
    stream << "{\"left\":" << padding.left << ",\"top\":" << padding.top
           << ",\"right\":" << padding.right << ",\"bottom\":" << padding.bottom
           << '}';
}

inline std::vector<std::size_t> encode_rle(
    const std::vector<std::uint8_t>& mask) {
    std::vector<std::size_t> runs{};
    if (mask.empty()) {
        return runs;
    }

    std::uint8_t current = 0;
    std::size_t count = 0;
    for (const std::uint8_t value : mask) {
        if (value == current) {
            ++count;
            continue;
        }

        runs.push_back(count);
        current = value;
        count = 1;
    }
    runs.push_back(count);
    return runs;
}

}  // namespace tools
