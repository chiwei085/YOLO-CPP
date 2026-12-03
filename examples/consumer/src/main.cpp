// The whole of a program that uses yolo_cpp: load a model, run an image,
// print what was found and save the annotated image.

#include <yolo/facade.hpp>
#include <yolo/visualize.hpp>

#include <iostream>

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: yolo_consumer <model.onnx> <image> <output>\n";
        return 2;
    }

    auto pipeline = yolo::create_pipeline(yolo::ModelSpec{.path = argv[1]});
    auto image = yolo::load_image(argv[2]);
    if (!pipeline.ok() || !image.ok()) {
        std::cerr << (pipeline.ok() ? image.error : pipeline.error).message
                  << '\n';
        return 1;
    }

    const yolo::InferenceResult result =
        (*pipeline.value)->run(image.value->view());
    if (const auto* detections = std::get_if<yolo::DetectionResult>(&result)) {
        for (const yolo::Detection& detection : detections->detections) {
            std::cout << detection.label.value_or("?") << ' ' << detection.score
                      << '\n';
        }
    }

    // draw() returns the result's own error when inference failed.
    yolo::Error error = yolo::draw(*image.value, result);
    if (error.ok()) {
        error = yolo::save_image(*image.value, argv[3]);
    }
    if (!error.ok()) {
        std::cerr << error.message << '\n';
        return 1;
    }

    return 0;
}
