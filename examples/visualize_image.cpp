// Run any supported model on an image, draw the result and save it.
//
//   mcpp run visualize_image -- <model.onnx> <input.jpg|png> <output.jpg|png>
//       [confidence] [font.ttf]

#include <cstdlib>
#include <iostream>
#include <memory>

#include "support/cli.hpp"
#include "yolo/facade.hpp"
#include "yolo/visualize.hpp"

int main(int argc, char** argv) {
    if (argc < 4 || argc > 6) {
        std::cerr << "usage: visualize_image <model.onnx> <input.jpg|png> "
                     "<output.jpg|png> [confidence] [font.ttf]\n";
        return 1;
    }

    // The task (detect, classify, seg, pose, obb) comes from the model file.
    yolo::PipelineOptions pipeline_options{};
    if (argc >= 5) {
        const float confidence = std::strtof(argv[4], nullptr);
        pipeline_options.detection.confidence_threshold = confidence;
        pipeline_options.segmentation.confidence_threshold = confidence;
        pipeline_options.pose.confidence_threshold = confidence;
        pipeline_options.obb.confidence_threshold = confidence;
    }

    auto pipeline_result =
        yolo::create_pipeline(yolo::ModelSpec{.path = argv[1]},
                              yolo::SessionOptions{}, pipeline_options);
    if (!pipeline_result.ok()) {
        return examples::print_error(pipeline_result.error);
    }
    const std::unique_ptr<yolo::Pipeline>& pipeline = *pipeline_result.value;

    auto image_result = yolo::load_image(argv[2]);
    if (!image_result.ok()) {
        return examples::print_error(image_result.error);
    }
    yolo::Image& image = *image_result.value;

    // With a TrueType font the text is antialiased; without one a built-in
    // bitmap font is used. DrawOptions also sets line width, colors and what
    // is shown.
    yolo::DrawOptions options{};
    if (argc == 6) {
        options.font = argv[5];
    }

    // draw() reports the result's own error when inference failed.
    if (const yolo::Error error =
            yolo::draw(image, pipeline->run(image.view()), options);
        !error.ok()) {
        return examples::print_error(error);
    }
    if (const yolo::Error error = yolo::save_image(image, argv[3]);
        !error.ok()) {
        return examples::print_error(error);
    }

    std::cout << "saved: " << argv[3] << '\n';
    return EXIT_SUCCESS;
}
