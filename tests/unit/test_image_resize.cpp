#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <vector>

#include "yolo/detail/image_resize.hpp"

namespace
{

void check(yolo::Size2i source_size, const std::vector<std::uint8_t>& source,
           yolo::Size2i target_size,
           const std::vector<std::uint8_t>& expected) {
    std::vector<std::uint8_t> resized(expected.size());
    yolo::detail::resize_bilinear_u8(source.data(), source_size,
                                     source_size.width * 3, 3, resized.data(),
                                     target_size, target_size.width * 3);
    CHECK(resized == expected);
}

// Expected values are cv2.resize(..., interpolation=cv2.INTER_LINEAR) output
// (OpenCV 4.13) for the same pixels.
TEST_CASE("bilinear resize matches OpenCV bit for bit", "[unit][preprocess]") {
    SECTION("upscale") {
        check({3, 2},
              {139, 74, 229, 241, 169, 65, 6, 160, 149, 106, 38, 175, 188, 205,
               175, 229, 98, 249},
              {5, 4},
              {139, 74,  229, 180, 112, 163, 241, 169, 65,  100, 163, 115,
               6,   160, 149, 131, 65,  216, 169, 110, 166, 228, 178, 93,
               128, 158, 141, 62,  145, 174, 114, 47,  189, 149, 106, 172,
               201, 196, 148, 184, 146, 193, 173, 114, 224, 106, 38,  175,
               139, 105, 175, 188, 205, 175, 212, 141, 219, 229, 98,  249});
    }
    SECTION("downscale") {
        check({7, 5},
              {95,  86,  147, 198, 66,  39,  106, 213, 171, 45,  167, 57,
               69,  81,  55,  14,  153, 178, 215, 76,  52,  39,  250, 72,
               215, 50,  161, 223, 112, 172, 161, 233, 38,  17,  89,  1,
               221, 6,   242, 127, 143, 6,   60,  210, 94,  25,  166, 33,
               249, 189, 12,  204, 33,  57,  124, 30,  199, 149, 202, 119,
               72,  220, 3,   209, 122, 136, 147, 77,  133, 82,  115, 87,
               162, 230, 70,  71,  240, 62,  47,  184, 31,  34,  63,  65,
               146, 197, 142, 253, 81,  133, 240, 113, 30,  247, 103, 122,
               31,  19,  42,  129, 141, 136, 33,  149, 161},
              {4, 3},
              {124, 111, 106, 137, 180, 156, 55,  97, 39,  147, 100, 98,
               47,  194, 71,  243, 170, 18,  134, 30, 181, 101, 213, 47,
               186, 137, 137, 191, 117, 56,  66,  99, 56,  59,  133, 118});
    }
    SECTION("halve") {
        check(
            {4, 4}, {107, 35,  107, 130, 72,  27,  217, 254, 99,  13,  195, 206,
                     59,  228, 235, 202, 183, 47,  69,  179, 82,  35,  71,  159,
                     110, 121, 77,  87,  3,   126, 44,  253, 233, 225, 90,  119,
                     137, 120, 30,  55,  33,  165, 87,  216, 229, 167, 3,   41},
            {2, 2}, {125, 130, 104, 84, 175, 137, 97, 69, 100, 131, 141, 156});
    }
}

}  // namespace
