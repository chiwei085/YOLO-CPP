// Classify a JPEG or PNG file and print the top classes.
//
//   mcpp run classify_image -- <model.onnx> <image>

#include <cstdlib>
#include <iostream>
#include <memory>

#include "support/cli.hpp"
#include "yolo/facade.hpp"
#include "yolo/image_io.hpp"

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: classify_image <model.onnx> <image.jpg|png>\n";
        return 1;
    }

    auto pipeline_result = yolo::create_pipeline(
        yolo::ModelSpec{.path = argv[1], .task = yolo::TaskKind::classify});
    if (!pipeline_result.ok()) {
        return examples::print_error(pipeline_result.error);
    }
    const std::unique_ptr<yolo::Pipeline>& pipeline = *pipeline_result.value;

    const auto image = yolo::load_image(argv[2]);
    if (!image.ok()) {
        return examples::print_error(image.error);
    }

    const yolo::ClassificationResult result =
        pipeline->classify(image.value->view());
    if (!result.ok()) {
        return examples::print_error(result.error);
    }

    for (const yolo::Classification& top : result.classes) {
        std::cout << examples::class_name(top.label, top.class_id)
                  << " score=" << top.score << '\n';
    }

    return EXIT_SUCCESS;
}
