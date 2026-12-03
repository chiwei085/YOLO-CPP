#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "yolo/facade.hpp"
#include "yolo/image_io.hpp"

namespace yolo
{

enum class ColorMode
{
    by_class,     // one color per class
    by_instance,  // one color per detection
};

// How results are drawn. The fields, their defaults and the drawing they
// control follow Ultralytics' `Results.plot()`.
struct DrawOptions
{
    bool conf{true};  // show the score beside the label
    int line_width{
        0};  // 0: from the image size, max(round((w + h) / 2 * 0.003), 2)
    int font_size{0};  // pixels; 0: from the image size
    // A TrueType font file. Text is then antialiased and may be any language
    // the font covers (labels are read as UTF-8). Empty: a built-in bitmap
    // font that covers ASCII.
    std::string font{};
    int kpt_radius{5};    // keypoint radius
    bool kpt_line{true};  // join keypoints into a skeleton (17-keypoint poses)
    bool labels{true};
    bool boxes{true};
    bool masks{true};
    bool probs{true};  // classification: list the top classes
    ColorMode color_mode{ColorMode::by_class};
    // Text color where the palette does not fix it (R, G, B).
    std::array<std::uint8_t, 3> txt_color{255, 255, 255};
};

// Draw a result onto the image it was computed from: boxes with a label and
// score, plus masks, skeletons, rotated boxes or the top classes, depending on
// the task. The image must be `rgb8` or `bgr8` (what `load_image` returns, or
// a copy of an OpenCV frame); any other format is an `invalid_argument` error.
// A result that carries an error is not drawn and its error is returned.
//
//   yolo::Image image = *yolo::load_image("in.jpg").value;
//   yolo::draw(image, pipeline->run(image.view()));
//   yolo::save_image(image, "out.jpg");
Error draw(Image& image, const DetectionResult& result,
           const DrawOptions& options = {});
Error draw(Image& image, const ClassificationResult& result,
           const DrawOptions& options = {});
Error draw(Image& image, const SegmentationResult& result,
           const DrawOptions& options = {});
Error draw(Image& image, const PoseResult& result,
           const DrawOptions& options = {});
Error draw(Image& image, const ObbResult& result,
           const DrawOptions& options = {});
Error draw(Image& image, const InferenceResult& result,
           const DrawOptions& options = {});

}  // namespace yolo
