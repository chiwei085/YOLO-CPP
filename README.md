# YOLO-CPP

Minimal YOLO runtime in C++20 with a small facade API and task coverage for
`detect`, `classify`, `seg`, `pose`, and `obb`.

## Supported Tasks

- supports `detect`, `classify`, `seg`, `pose`, and `obb`
- includes integration tests and parity tooling
- reads JPEG / PNG directly, and class names from the model file
- draws results onto the image (boxes, labels, masks, skeletons) and saves it
- no dependency beyond ONNX Runtime

## Install

Linux x86_64.

### The `yoco` command

`yoco` (You Only C++ Once) runs a model on images from the shell.

```bash
curl -fsSL https://raw.githubusercontent.com/chiwei085/YOLO-CPP/main/install.sh | sh
```

This unpacks the latest release into `~/.local/share/yoco` and puts `yoco`
in `~/.local/bin`; it carries every library it needs. If `~/.local/bin` is not
on your `PATH`, the installer prints the line that adds it. To uninstall,
delete those two paths. Or download `yoco-<version>-linux-x86_64.tar.gz` from
the [releases](https://github.com/chiwei085/YOLO-CPP/releases) and unpack it
anywhere.

### The library

In a project built with [mcpp](https://github.com/mcpp-community/mcpp), add
it to `mcpp.toml`:

```toml
[dependencies]
yolo_cpp = { git = "https://github.com/chiwei085/YOLO-CPP.git", tag = "v0.2.0" }
```

In a project built with CMake, download
`yolo_cpp-sdk-<version>-linux-x86_64.tar.gz` from the releases (headers,
`libyolo_cpp.a`, ONNX Runtime, CMake and pkg-config files) and point CMake at
it:

```cmake
find_package(yolo_cpp REQUIRED)   # -DCMAKE_PREFIX_PATH=/path/to/yolo_cpp-sdk-...
target_link_libraries(app PRIVATE yolo_cpp::yolo_cpp)
```

Without CMake, use `pkg-config --cflags --libs yolo_cpp` with
`PKG_CONFIG_PATH` set to the SDK's `lib/pkgconfig`. The library needs C++20;
the SDK is built with GCC 16 and checked with GCC 13.

[`examples/consumer`](examples/consumer) is a complete project with both an
`mcpp.toml` and a `CMakeLists.txt`.

### From source

Install mcpp (`xlings install mcpp -y`); it fetches the toolchain (GCC 16) and
the dependencies declared in [`mcpp.toml`](mcpp.toml). `mcpp build` builds the
library, the `yoco` command, the examples and the tools; `mcpp run yoco --
<arguments>` runs the command from the checkout.

## Get a Model

Models are Ultralytics ONNX exports. Export one with the Ultralytics Python
command-line tool:

```bash
yolo export model=your_weights.pt format=onnx
```

Class names and the task are read from the exported file.

## Quick Start: Command Line

```bash
yoco predict /path/to/model.onnx /path/to/image.jpg --save output.jpg
```

Output for `yolov8n.onnx` (from `tools/fetch_models.sh`) on
`examples/assets/detect_demo.jpg`:

```text
examples/assets/detect_demo.jpg:
  dog 0.932301 box=(130.55, 218.268, 177.96, 322.101)
  bicycle 0.896984 box=(131.968, 134.547, 436.193, 285.017)
  car 0.617237 box=(467.003, 75.9704, 225.617, 95.6761)
  truck 0.473041 box=(467.22, 75.2828, 225.853, 96.6499)
  saved: output.jpg
```

Boxes are `x, y, width, height` in pixels of the original image. The same
command serves detect, classify, segment, pose and obb models. Images may be
JPEG, PNG, BMP or PPM.

| Option | Meaning |
| --- | --- |
| `--save <path>` | write the annotated image (`.jpg` / `.png`); with several input images, a directory |
| `--conf <0..1>` | confidence threshold (default `0.25`) |
| `--iou <0..1>` | NMS IoU threshold (default `0.45`) |
| `--font <file.ttf>` | TrueType font for labels: antialiased, any language |
| `--line-width <n>` | box line width in pixels |
| `--no-labels`, `--no-conf` | hide labels, or only their scores |

`yoco info /path/to/model.onnx` shows a model's task, input size and class
names; `yoco predict --help` lists every option.

## Quick Start: C++ API

The same thing from your own code: create a pipeline once, run it on images,
read the structured result.

```cpp
#include <iostream>

#include <yolo/facade.hpp>
#include <yolo/visualize.hpp>

int main() {
    // Loading the model is the expensive part: create the pipeline once.
    auto pipeline = yolo::create_pipeline(
        yolo::ModelSpec{.path = "/path/to/model.onnx"});
    auto image = yolo::load_image("/path/to/image.jpg");  // JPEG, PNG, BMP, PPM
    if (!pipeline.ok() || !image.ok()) {
        std::cerr << (pipeline.ok() ? image.error : pipeline.error).message
                  << '\n';
        return 1;
    }

    // detect() for a detection model; classify(), segment(), estimate_pose()
    // and detect_obb() for the others, or run() for whatever the model is.
    const yolo::DetectionResult result =
        (*pipeline.value)->detect(image.value->view());
    if (!result.ok()) {
        std::cerr << result.error.message << '\n';
        return 1;
    }

    for (const yolo::Detection& detection : result.detections) {
        std::cout << detection.label.value_or("?") << ' ' << detection.score
                  << " at " << detection.bbox.x << ", " << detection.bbox.y
                  << '\n';
    }

    // Optional: draw the result and save it.
    yolo::draw(*image.value, result);
    yolo::save_image(*image.value, "output.jpg");
}
```

Errors are returned, not thrown: every result carries an `error`, and `ok()`
says whether it is usable. An image you already hold in memory (an OpenCV
frame, a camera buffer) is passed as a `yolo::ImageView` without copying.

- [Get Started](docs/get_started.md): the tutorial, with options, the other
  tasks and in-memory images
- [API overview](docs/api_overview.md): every public type, threading and
  validation rules
- [`examples/`](examples/README.md): small complete programs

## Visualization

`yoco predict --save` and `yolo::draw` produce the same picture. It follows
Ultralytics' `Results.plot()` (palettes, sizes, label placement), and
`yolo::DrawOptions` has the same options: line width, font size, what to
show, coloring by class or by instance. With a TrueType font (`--font`,
`DrawOptions::font`) text is antialiased and may be in any language; without
one a built-in bitmap font is used. No dependency beyond the library itself.

Example outputs (`yolov8n`, `yolov8n-seg`, `yolov8n-pose`, confidence 0.5):

![Detect example](docs/images/examples/detect.jpg)

![Segmentation example](docs/images/examples/seg.jpg)

![Pose example](docs/images/examples/pose.jpg)

## Build Notes

Builds are CPU-only: the mcpp index carries the official ONNX Runtime CPU SDK.
For an optimized build, add `--profile release`.

## Tests

Build and run everything:

```bash
mcpp test
```

Model-free layers only:

```bash
mcpp test unit component adapter
```

Test layers:

- `tests/unit`: helper contracts and semantics
- `tests/component`: decode, preprocess, postprocess behavior with synthetic data
- `tests/adapter`: Ultralytics probe/binding behavior and task constraints
- `tests/integration`: model-backed pipeline tests
- `tests/parity`: manual parity checks against Ultralytics Python

Each directory is one test program compiled as a single translation unit: a new
`test_*.cpp` must be added to that directory's `all.cpp` (CI checks this).

`unit` / `component` / `adapter` tests are model-free. Integration tests,
parity checks and the release check use the ONNX models under
`tests/assets/models/`, which are not part of the repository: download them
once with

```bash
tools/fetch_models.sh
```

Integration tests skip when a model is missing.

More detail lives in [`tests/README.md`](tests/README.md).

## Validation And Tools

- parity checks are available through the Python tooling under
  [`tests/parity`](tests/parity)
- `pose` and `obb` include extra debug helpers for parity investigation

Run parity manually with the project test environment:

```bash
uv run python tests/parity/run_parity.py --check
```

Run the staged segmentation debug dump:

```bash
uv run python tests/parity/run_segmentation_debug.py
```

Run the staged pose debug dump:

```bash
uv run python tests/parity/run_pose_debug.py
```

Run the staged OBB debug dump:

```bash
uv run python tests/parity/run_obb_debug.py
```

More detail lives in [`tests/parity/README.md`](tests/parity/README.md),
[`tools/README.md`](tools/README.md), and
[`docs/README.md`](docs/README.md).

## License

[MIT](LICENSE)
