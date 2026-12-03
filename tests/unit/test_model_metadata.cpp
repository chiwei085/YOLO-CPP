#include <catch2/catch_test_macros.hpp>

#include <string>
#include <vector>

#include "yolo/detail/onnx_session.hpp"
#include "yolo/image_io.hpp"
#include "yolo/visualize.hpp"

namespace
{

TEST_CASE("class names are read from an Ultralytics names dict",
          "[unit][metadata]") {
    using yolo::detail::parse_class_names;
    CHECK(parse_class_names("{0: 'person', 1: 'traffic light'}") ==
          std::vector<std::string>{"person", "traffic light"});
    CHECK(parse_class_names(R"({0: "potter's wheel", 1: 'a\\b'})") ==
          std::vector<std::string>{"potter's wheel", "a\\b"});
    CHECK(parse_class_names("{}").empty());
    CHECK(parse_class_names("{0: 'unterminated").empty());
    CHECK(parse_class_names("not a dict: 3").empty());
}

TEST_CASE("load_image decodes a JPEG and reports a missing file",
          "[unit][image_io]") {
    const auto image = yolo::load_image("examples/assets/detect_demo.jpg");
    REQUIRE(image.ok());
    CHECK(image.value->size.width == 768);
    CHECK(image.value->size.height == 576);
    CHECK(image.value->view().bytes.size() == 768U * 576U * 3U);

    const auto missing = yolo::load_image("no/such/image.png");
    CHECK(missing.error.code == yolo::ErrorCode::io_error);
}

TEST_CASE("draw marks a detection's box and rejects what it cannot draw on",
          "[unit][visualize]") {
    yolo::Image image{.pixels = std::vector<std::byte>(64 * 64 * 3),
                      .size = {64, 64}};
    const auto pixel_set = [&](int x, int y) {
        return image.pixels[static_cast<std::size_t>(y * 64 + x) * 3] !=
               std::byte{0};
    };

    yolo::DetectionResult result{};
    result.detections.push_back(
        {.bbox = {20.0F, 30.0F, 30.0F, 20.0F}, .score = 0.9F, .class_id = 0});
    REQUIRE(yolo::draw(image, yolo::InferenceResult{result}).ok());
    CHECK(pixel_set(20, 40));        // left edge
    CHECK(pixel_set(49, 40));        // right edge
    CHECK_FALSE(pixel_set(35, 40));  // interior untouched
    CHECK_FALSE(pixel_set(60, 60));  // outside untouched

    // A box far outside the image is clipped, not written out of bounds.
    result.detections[0].bbox = {-500.0F, -500.0F, 2000.0F, 2000.0F};
    CHECK(yolo::draw(image, result).ok());

    // Options: nothing is drawn with boxes off, and a font file that cannot
    // be read is an error rather than a silent fallback.
    yolo::Image blank{.pixels = std::vector<std::byte>(64 * 64 * 3),
                      .size = {64, 64}};
    result.detections[0].bbox = {20.0F, 30.0F, 30.0F, 20.0F};
    REQUIRE(yolo::draw(blank, result, yolo::DrawOptions{.boxes = false}).ok());
    CHECK(blank.pixels == std::vector<std::byte>(64 * 64 * 3));
    CHECK(yolo::draw(blank, result, yolo::DrawOptions{.font = "no/font.ttf"})
              .code == yolo::ErrorCode::io_error);

    image.format = yolo::PixelFormat::gray8;
    CHECK(yolo::draw(image, result).code == yolo::ErrorCode::invalid_argument);

    image.format = yolo::PixelFormat::rgb8;
    result.error = yolo::make_error(yolo::ErrorCode::backend_error, "failed");
    CHECK(yolo::draw(image, result).code == yolo::ErrorCode::backend_error);
}

}  // namespace
