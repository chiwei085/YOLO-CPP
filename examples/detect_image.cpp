// Detect objects in a JPEG or PNG file and print them.
//
//   mcpp run detect_image -- <model.onnx> <image> [confidence]

#include <cstdlib>
#include <iostream>
#include <memory>

#include "support/cli.hpp"
#include "yolo/facade.hpp"
#include "yolo/image_io.hpp"

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::cerr << "usage: detect_image <model.onnx> <image.jpg|png> "
                     "[confidence]\n";
        return 1;
    }

    yolo::PipelineOptions options{};
    if (argc == 4) {
        options.detection.confidence_threshold = std::strtof(argv[3], nullptr);
    }

    // Create the pipeline once and reuse it for every image: loading the
    // model is the expensive part.
    auto pipeline_result = yolo::create_pipeline(
        yolo::ModelSpec{.path = argv[1]}, yolo::SessionOptions{}, options);
    if (!pipeline_result.ok()) {
        return examples::print_error(pipeline_result.error);
    }
    const std::unique_ptr<yolo::Pipeline>& pipeline = *pipeline_result.value;

    // The image owns its pixels; the view passed to detect() must stay valid
    // only for the duration of the call.
    const auto image = yolo::load_image(argv[2]);
    if (!image.ok()) {
        return examples::print_error(image.error);
    }

    const yolo::DetectionResult result = pipeline->detect(image.value->view());
    if (!result.ok()) {
        return examples::print_error(result.error);
    }

    // Boxes are x, y, width, height in pixels of the original image.
    std::cout << "detections: " << result.detections.size() << '\n';
    for (const yolo::Detection& detection : result.detections) {
        std::cout << examples::class_name(detection.label, detection.class_id)
                  << " score=" << detection.score << " box=("
                  << detection.bbox.x << ", " << detection.bbox.y << ", "
                  << detection.bbox.width << ", " << detection.bbox.height
                  << ")\n";
    }

    return EXIT_SUCCESS;
}
