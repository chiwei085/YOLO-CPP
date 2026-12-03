# Get Started

YOLO-CPP has a small usage model:

1. create a pipeline from a model
2. provide an image as `yolo::ImageView`
3. call a task entry point such as `detect(...)`
4. inspect the structured result

If you already have the library built or installed, this is the fastest way to
start using it from your own C++ code.

## Detect Objects in an Image

This is [`examples/detect_image.cpp`](../examples/detect_image.cpp) in short.
Run it on the test model and the bundled image to see real detections
(`tools/fetch_models.sh` downloads the test models once):

```bash
tools/fetch_models.sh
mcpp run detect_image -- tests/assets/models/yolov8n.onnx examples/assets/detect_demo.jpg
```

```cpp
#include <iostream>

#include "yolo/facade.hpp"
#include "yolo/image_io.hpp"

int main() {
    // 1. Create the pipeline once and reuse it: loading the model is the
    //    expensive part. Options such as the confidence threshold go here.
    yolo::PipelineOptions options{};
    options.detection.confidence_threshold = 0.4F;

    auto pipeline_result = yolo::create_pipeline(
        yolo::ModelSpec{.path = "tests/assets/models/yolov8n.onnx"},
        yolo::SessionOptions{}, options);
    if (!pipeline_result.ok()) {
        std::cerr << pipeline_result.error.message << '\n';
        return 1;
    }
    const auto& pipeline = *pipeline_result.value;

    // 2. Read a JPEG, PNG, BMP or PPM file.
    const auto image = yolo::load_image("examples/assets/detect_demo.jpg");
    if (!image.ok()) {
        std::cerr << image.error.message << '\n';
        return 1;
    }

    // 3. Run. Call detect() again for every further image.
    const yolo::DetectionResult result = pipeline->detect(image.value->view());
    if (!result.ok()) {
        std::cerr << result.error.message << '\n';
        return 1;
    }

    // 4. Read the results.
    for (const auto& detection : result.detections) {
        std::cout << detection.label.value_or("class " +
                                              std::to_string(detection.class_id))
                  << " score=" << detection.score << " box=(" << detection.bbox.x
                  << ", " << detection.bbox.y << ", " << detection.bbox.width
                  << ", " << detection.bbox.height << ")\n";
    }
}
```

What the results mean:

- `bbox` is `x, y, width, height` in pixels of the **original image**, with
  `x, y` the top-left corner. Letterboxing is already undone.
- `label` is the class name stored in the model file by the Ultralytics export,
  so a custom-trained model shows its own names. Set `ModelSpec::labels` to
  override them; without either, only `class_id` is available.
- Lower `confidence_threshold` to see more, weaker detections; raise it to keep
  only the confident ones. Thresholds must lie in `[0, 1]`.

## Which Factory to Use

Use `yolo::create_pipeline`. It reports a model that is missing or unsupported
immediately, as the error of its `Result`, and it picks the task from the model
file. The task-specific factories (`create_detector` and the like) return an
object even when loading failed and report that error from the first `run()`;
they exist for code that wants a single-task interface.

## Other Task Entry Points

After pipeline creation, the main task calls are:

- `classify(...)`
- `segment(...)`
- `estimate_pose(...)`
- `detect_obb(...)`
- `run_raw(...)`

These all follow the same general pattern:

1. create or reuse a pipeline
2. provide input data
3. check the returned result object
4. read the task-specific structured output

## Image Input

`yolo::load_image` covers files. For frames you already hold in memory (a
camera SDK, OpenCV, shared memory) build a `yolo::ImageView` over them; nothing
is copied:

```cpp
yolo::ImageView view{
    .bytes = {pixels, height * stride},   // std::span<const std::byte>
    .size = {width, height},
    .stride_bytes = stride,               // bytes per row, padding included
    .format = yolo::PixelFormat::bgr8,    // what OpenCV's cv::Mat holds
};
```

The view does not own the pixels: they must stay valid, and unchanged, until
the call returns. A buffer smaller than the size and stride declare is rejected.

## Next Steps

- Read [API Overview](api_overview.md) for the main public types and entry
  points.
- Read [../examples/README.md](../examples/README.md) if you want small
  end-to-end sample programs.
- Read [../README.md](../README.md) for build, setup, and test details.
