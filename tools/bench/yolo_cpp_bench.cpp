// Per-stage latency of a pipeline on one image: the median over N runs of
// preprocessing alone, preprocessing plus inference (run_raw), and the whole
// task (run). Postprocessing is the difference of the last two.

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "ppm_loader/image_ppm.hpp"
#include "support/cli.hpp"
#include "yolo/detail/image_preprocess.hpp"
#include "yolo/facade.hpp"

namespace
{

using Clock = std::chrono::steady_clock;

template <typename Fn>
double median_ms(int iterations, Fn&& fn) {
    std::vector<double> samples{};
    samples.reserve(static_cast<std::size_t>(iterations));
    for (int i = 0; i < iterations; ++i) {
        const auto start = Clock::now();
        fn();
        samples.push_back(
            std::chrono::duration<double, std::milli>(Clock::now() - start)
                .count());
    }

    std::nth_element(samples.begin(), samples.begin() + samples.size() / 2,
                     samples.end());
    return samples[samples.size() / 2];
}

yolo::TaskKind parse_task(std::string_view value) {
    if (value == "classify") {
        return yolo::TaskKind::classify;
    }
    if (value == "seg") {
        return yolo::TaskKind::seg;
    }
    if (value == "pose") {
        return yolo::TaskKind::pose;
    }
    if (value == "obb") {
        return yolo::TaskKind::obb;
    }

    return yolo::TaskKind::detect;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: yolo_cpp_bench <detect|classify|seg|pose|obb> "
                     "<model.onnx> <image.ppm> [iterations=50]\n";
        return EXIT_FAILURE;
    }

    const int iterations = argc > 4 ? std::max(1, std::atoi(argv[4])) : 50;

    auto image_result = examples::load_ppm_image(argv[3]);
    if (!image_result.ok()) {
        return examples::print_error(image_result.error);
    }
    const yolo::ImageView image = image_result.value->view();

    const auto create_start = Clock::now();
    auto pipeline_result = yolo::create_pipeline(
        yolo::ModelSpec{.path = argv[2], .task = parse_task(argv[1])});
    const double create_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - create_start)
            .count();
    if (!pipeline_result.ok()) {
        return examples::print_error(pipeline_result.error);
    }
    const yolo::Pipeline& pipeline = **pipeline_result.value;
    const yolo::PipelineInfo& info = pipeline.info();

    for (int i = 0; i < 3; ++i) {
        const auto warmup = pipeline.run(image);
        const yolo::Error& error = std::visit(
            [](const auto& result) -> const yolo::Error& {
                return result.error;
            },
            warmup);
        if (!error.ok()) {
            return examples::print_error(error);
        }
    }

    const double preprocess_ms = median_ms(iterations, [&] {
        (void)yolo::detail::preprocess_image(image, *info.preprocess,
                                             info.inputs.front().name);
    });
    const double raw_ms =
        median_ms(iterations, [&] { (void)pipeline.run_raw(image); });
    const double total_ms =
        median_ms(iterations, [&] { (void)pipeline.run(image); });

    std::cout << argv[1] << " create=" << create_ms
              << "ms preprocess=" << preprocess_ms
              << "ms preprocess+inference=" << raw_ms << "ms total=" << total_ms
              << "ms postprocess~=" << total_ms - raw_ms << "ms ("
              << image.size.width << 'x' << image.size.height << ", "
              << iterations << " runs)\n";
    return EXIT_SUCCESS;
}
