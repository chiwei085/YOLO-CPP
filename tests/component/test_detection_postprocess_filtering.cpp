#include <catch2/catch_test_macros.hpp>

#include "../test_utils.hpp"
#include "yolo/detail/detection_runtime.hpp"

namespace
{

TEST_CASE("detection postprocess filtering handles empty and low-confidence inputs",
          "[component][detection]") {
    const auto empty = yolo::detail::postprocess_detections(
        {}, yolo::test::direct_record(),
        yolo::DetectionOptions{.confidence_threshold = 0.5F},
        yolo::test::detect_model());
    CHECK(empty.empty());

    const auto low = yolo::detail::postprocess_detections(
        {{.bbox = {0.0F, 0.0F, 10.0F, 10.0F}, .score = 0.2F, .class_id = 0}},
        yolo::test::direct_record(),
        yolo::DetectionOptions{.confidence_threshold = 0.5F},
        yolo::test::detect_model());
    CHECK(low.empty());

    const auto none_wanted = yolo::detail::postprocess_detections(
        {{.bbox = {0.0F, 0.0F, 10.0F, 10.0F}, .score = 0.9F, .class_id = 0}},
        yolo::test::direct_record(),
        yolo::DetectionOptions{.max_detections = 0},
        yolo::test::detect_model());
    CHECK(none_wanted.empty());
}

TEST_CASE("detection postprocess filtering keeps valid proposals by class",
          "[component][detection]") {
    const auto detections = yolo::detail::postprocess_detections(
        {
            {.bbox = {10.0F, 10.0F, 20.0F, 20.0F},
             .score = 0.95F,
             .class_id = 1},
            {.bbox = {50.0F, 50.0F, 20.0F, 20.0F},
             .score = 0.75F,
             .class_id = 2},
            {.bbox = {20.0F, 20.0F, 0.0F, 10.0F},
             .score = 0.99F,
             .class_id = 0},
        },
        yolo::test::direct_record(),
        yolo::DetectionOptions{
            .confidence_threshold = 0.5F,
            .nms_iou_threshold = 0.5F,
            .max_detections = 10,
            .class_agnostic_nms = false,
        },
        yolo::test::detect_model());

    REQUIRE(detections.size() == 2);
    CHECK(detections[0].class_id == 1);
    CHECK(detections[1].class_id == 2);
}

}  // namespace
