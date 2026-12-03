// The `yoco` command: run a model on images from the shell.
//
//   yoco predict <model.onnx> <image>... [options]
//   yoco info <model.onnx>
//   yoco --help

#include <CLI/CLI.hpp>

#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "yolo/facade.hpp"
#include "yolo/version.hpp"
#include "yolo/visualize.hpp"

namespace
{

int fail(const yolo::Error& error) {
    std::cerr << "error: " << error.message << '\n';
    if (error.context.has_value()) {
        if (error.context->expected.has_value()) {
            std::cerr << "  expected: " << *error.context->expected << '\n';
        }
        if (error.context->actual.has_value()) {
            std::cerr << "  actual:   " << *error.context->actual << '\n';
        }
    }

    return 1;
}

std::string_view task_name(yolo::TaskKind task) {
    switch (task) {
        case yolo::TaskKind::detect:
            return "detect";
        case yolo::TaskKind::classify:
            return "classify";
        case yolo::TaskKind::seg:
            return "segment";
        case yolo::TaskKind::pose:
            return "pose";
        case yolo::TaskKind::obb:
            return "obb";
    }

    return "unknown";
}

std::string name_of(const std::optional<std::string>& label,
                    yolo::ClassId class_id) {
    return label.value_or(std::to_string(class_id));
}

std::ostream& operator<<(std::ostream& out, const yolo::RectF& box) {
    return out << "box=(" << box.x << ", " << box.y << ", " << box.width << ", "
               << box.height << ")";
}

// One line per result. Boxes are x, y, width, height in image pixels.
struct Printer
{
    void operator()(const yolo::DetectionResult& result) const {
        for (const auto& item : result.detections) {
            std::cout << "  " << name_of(item.label, item.class_id) << ' '
                      << item.score << ' ' << item.bbox << '\n';
        }
    }

    void operator()(const yolo::ClassificationResult& result) const {
        for (const auto& item : result.classes) {
            std::cout << "  " << name_of(item.label, item.class_id) << ' '
                      << item.score << '\n';
        }
    }

    void operator()(const yolo::SegmentationResult& result) const {
        for (const auto& item : result.instances) {
            std::size_t area = 0;
            for (const std::uint8_t value : item.mask.data) {
                area += value != 0 ? 1U : 0U;
            }
            std::cout << "  " << name_of(item.label, item.class_id) << ' '
                      << item.score << ' ' << item.bbox
                      << " mask_pixels=" << area << '\n';
        }
    }

    void operator()(const yolo::PoseResult& result) const {
        for (const auto& item : result.poses) {
            std::cout << "  " << name_of(item.label, item.class_id) << ' '
                      << item.score << ' ' << item.bbox << " keypoints=";
            for (const auto& keypoint : item.keypoints) {
                std::cout << '(' << keypoint.point.x << ", " << keypoint.point.y
                          << ", " << keypoint.score << ')';
            }
            std::cout << '\n';
        }
    }

    void operator()(const yolo::ObbResult& result) const {
        for (const auto& item : result.boxes) {
            std::cout << "  " << name_of(item.label, item.class_id) << ' '
                      << item.score << " center=(" << item.box.center.x << ", "
                      << item.box.center.y << ") size=(" << item.box.size.width
                      << ", " << item.box.size.height
                      << ") angle=" << item.box.angle_degrees() << "deg\n";
        }
    }
};

int info(const std::string& model) {
    auto pipeline = yolo::create_pipeline(yolo::ModelSpec{.path = model});
    if (!pipeline.ok()) {
        return fail(pipeline.error);
    }

    const yolo::PipelineInfo& description = (*pipeline.value)->info();
    std::cout << "task: " << task_name(description.model.task) << '\n';
    if (description.model.input_size.has_value()) {
        std::cout << "input: " << description.model.input_size->width << 'x'
                  << description.model.input_size->height << '\n';
    }
    std::cout << "classes: " << description.model.labels.size() << '\n';
    for (std::size_t i = 0; i < description.model.labels.size(); ++i) {
        std::cout << "  " << i << ": " << description.model.labels[i] << '\n';
    }

    return 0;
}

struct PredictArguments
{
    std::string model{};
    std::vector<std::string> images{};
    std::string save{};
    float confidence{0.25F};
    float iou{0.45F};
    yolo::DrawOptions draw{};
};

int predict(const PredictArguments& arguments) {
    const float confidence = arguments.confidence;
    const float iou = arguments.iou;
    const std::string& save = arguments.save;
    yolo::PipelineOptions options{};
    options.detection.confidence_threshold = confidence;
    options.detection.nms_iou_threshold = iou;
    options.segmentation.confidence_threshold = confidence;
    options.segmentation.nms_iou_threshold = iou;
    options.pose.confidence_threshold = confidence;
    options.pose.nms_iou_threshold = iou;
    options.obb.confidence_threshold = confidence;
    options.obb.nms_iou_threshold = iou;

    auto pipeline =
        yolo::create_pipeline(yolo::ModelSpec{.path = arguments.model},
                              yolo::SessionOptions{}, options);
    if (!pipeline.ok()) {
        return fail(pipeline.error);
    }

    const bool several = arguments.images.size() > 1;
    if (several && !save.empty()) {
        std::error_code ignored{};
        std::filesystem::create_directories(save, ignored);
    }

    for (const std::string& image_path : arguments.images) {
        auto image = yolo::load_image(image_path);
        if (!image.ok()) {
            return fail(image.error);
        }

        const yolo::InferenceResult result =
            (*pipeline.value)->run(image.value->view());
        if (const yolo::Error& error = std::visit(
                [](const auto& task_result) -> const yolo::Error& {
                    return task_result.error;
                },
                result);
            !error.ok()) {
            return fail(error);
        }

        std::cout << image_path << ":\n";
        std::visit(Printer{}, result);

        if (!save.empty()) {
            const std::string path =
                several ? (std::filesystem::path{save} /
                           std::filesystem::path{image_path}.filename())
                              .string()
                        : save;
            if (const yolo::Error error =
                    yolo::draw(*image.value, result, arguments.draw);
                !error.ok()) {
                return fail(error);
            }
            if (const yolo::Error error = yolo::save_image(*image.value, path);
                !error.ok()) {
                return fail(error);
            }
            std::cout << "  saved: " << path << '\n';
        }
    }

    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    CLI::App app{
        "Run Ultralytics YOLO ONNX models (detect, classify, segment, "
        "pose, obb).\nExport a model with: yolo export "
        "model=<weights>.pt format=onnx"};
    app.name("yoco");
    app.set_version_flag("--version", "yoco " + std::string{yolo::kVersion});
    app.require_subcommand(1);

    PredictArguments arguments{};
    bool no_labels = false;
    bool no_conf = false;
    CLI::App* predict_command = app.add_subcommand(
        "predict", "Run a model on images and print the results");
    predict_command->add_option("model", arguments.model, "ONNX model")
        ->required();
    predict_command
        ->add_option("images", arguments.images, "JPEG, PNG, BMP or PPM images")
        ->required();
    predict_command
        ->add_option("--conf", arguments.confidence, "Confidence threshold")
        ->check(CLI::Range(0.0F, 1.0F))
        ->capture_default_str();
    predict_command->add_option("--iou", arguments.iou, "NMS IoU threshold")
        ->check(CLI::Range(0.0F, 1.0F))
        ->capture_default_str();
    predict_command->add_option(
        "--save", arguments.save,
        "Save the annotated image (.jpg or .png); with several images, a "
        "directory to save them into");
    predict_command
        ->add_option("--font", arguments.draw.font,
                     "TrueType font for labels (antialiased, any language)")
        ->check(CLI::ExistingFile);
    predict_command
        ->add_option("--line-width", arguments.draw.line_width,
                     "Box line width in pixels (default: from image size)")
        ->check(CLI::PositiveNumber);
    predict_command->add_flag("--no-labels", no_labels,
                              "Draw boxes without labels");
    predict_command->add_flag("--no-conf", no_conf,
                              "Leave scores out of labels");

    std::string info_model{};
    CLI::App* info_command = app.add_subcommand(
        "info", "Show a model's task, input size and class names");
    info_command->add_option("model", info_model, "ONNX model")->required();

    CLI11_PARSE(app, argc, argv);

    if (info_command->parsed()) {
        return info(info_model);
    }

    arguments.draw.labels = !no_labels;
    arguments.draw.conf = !no_conf;
    return predict(arguments);
}
