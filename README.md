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

Linux x86_64. Pick the one that matches how you want to use it.

### The `yolo` command

Download `yolo-<version>-linux-x86_64.tar.gz` from the
[releases](https://github.com/chiwei085/YOLO-CPP/releases) and unpack it. It
carries every library it needs; nothing else has to be installed.

```bash
./yolo predict /path/to/model.onnx /path/to/image.jpg --save output.jpg
./yolo info /path/to/model.onnx
./yolo predict --help
```

`predict` prints one line per result and, with `--save`, writes the annotated
image. The task is read from the model, so the same command serves detect,
classify, segment, pose and obb models.

### In a C++ project built with mcpp

```toml
[dependencies]
yolo_cpp = { git = "https://github.com/chiwei085/YOLO-CPP.git", tag = "v0.2.0" }
```

[`examples/consumer`](examples/consumer) is a complete project that does this.

### In a C++ project built with CMake (or anything else)

Download `yolo_cpp-sdk-<version>-linux-x86_64.tar.gz` from the releases. It
holds the headers, `libyolo_cpp.a`, ONNX Runtime, and CMake and pkg-config
files.

```cmake
find_package(yolo_cpp REQUIRED)   # -DCMAKE_PREFIX_PATH=/path/to/yolo_cpp-sdk-...
target_link_libraries(app PRIVATE yolo_cpp::yolo_cpp)
```

Without CMake: `pkg-config --cflags --libs yolo_cpp` with `PKG_CONFIG_PATH`
set to the SDK's `lib/pkgconfig`. The library needs C++20; it is built with
GCC 16 and checked with GCC 13.

### From source

Install [mcpp](https://github.com/mcpp-community/mcpp)
(`xlings install mcpp -y`). It fetches the toolchain (GCC 16) and the
dependencies declared in [`mcpp.toml`](mcpp.toml). `mcpp build` builds the
library, the `yolo` command, the examples and the tools;
`tools/release/package.sh` builds the two release archives into `dist/`.

## Quick Start

Run detect on a `jpg` / `png`:

```bash
mcpp run detect_image -- /path/to/model.onnx /path/to/image.jpg
```

Output for `yolov8n.onnx` on `examples/assets/detect_demo.jpg`:

```text
detections: 4
dog score=0.932301 box=(130.55, 218.268, 177.96, 322.101)
bicycle score=0.896984 box=(131.968, 134.547, 436.193, 285.017)
car score=0.617237 box=(467.003, 75.9704, 225.617, 95.6761)
truck score=0.473041 box=(467.22, 75.2828, 225.853, 96.6499)
```

Boxes are `x, y, width, height` in pixels of the original image. Class names
come from the model file. A third argument sets the confidence threshold:

```bash
mcpp run detect_image -- /path/to/model.onnx /path/to/image.jpg 0.6
```

Classification works the same way:

```bash
mcpp run classify_image -- /path/to/model.onnx /path/to/image.jpg
```

To use your own model, export it from Ultralytics and pass its path:

```bash
yolo export model=your_weights.pt format=onnx
```

Images may be JPEG, PNG, BMP or PPM. Using the library from your own code is
covered in [Get Started](docs/get_started.md).

### Visualization

Drawing results is part of the library (`yolo::draw`, `yolo::save_image`), with
no extra dependency. `visualize_image` works with any of the five tasks:

```bash
mcpp run visualize_image -- /path/to/model.onnx /path/to/image.jpg output.jpg [confidence] [font.ttf]
```

In code:

```cpp
yolo::Image image = *yolo::load_image("image.jpg").value;
yolo::draw(image, pipeline->run(image.view()));
yolo::save_image(image, "output.jpg");
```

The output follows Ultralytics' `Results.plot()` (palettes, sizes, label
placement), and `yolo::DrawOptions` has the same options. Set
`DrawOptions::font` to a TrueType file for antialiased text in any language;
without one a built-in bitmap font is used.

Example outputs (`yolov8n`, `yolov8n-seg`, `yolov8n-pose`, confidence 0.5):

![Detect example](docs/images/examples/detect.jpg)

![Segmentation example](docs/images/examples/seg.jpg)

![Pose example](docs/images/examples/pose.jpg)

The source layout of the examples is summarized in
[`examples/README.md`](examples/README.md).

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

`unit` / `component` / `adapter` tests are model-free. Integration tests load
the ONNX assets under `tests/assets/models/` and skip when one cannot be
loaded.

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
