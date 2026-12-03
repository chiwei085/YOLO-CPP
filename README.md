# YOLO-CPP

Minimal YOLO runtime in C++20 with a small facade API and task coverage for
`detect`, `classify`, `seg`, `pose`, and `obb`.

## Supported Tasks

- supports `detect`, `classify`, `seg`, `pose`, and `obb`
- includes integration tests and parity tooling
- includes both minimal examples and OpenCV visualization examples

## Prerequisites

- [mcpp](https://github.com/mcpp-community/mcpp) (`xlings install mcpp -y`)

mcpp fetches the toolchain (GCC 16) and the dependencies declared in [`mcpp.toml`](mcpp.toml).

## Quick Start

### Minimal Route

Build the library, the PPM examples, and the tools:

```bash
mcpp build
```

Run detect:

```bash
mcpp run detect_image -- /path/to/model.onnx /path/to/image.ppm
```

Run classify:

```bash
mcpp run classify_image -- /path/to/model.onnx /path/to/image.ppm
```

If your input starts as `jpg` / `png`, convert it first:

```bash
magick input.jpg output.ppm
```

### OpenCV Visualization Route

This route is intentionally a local demo path, not part of the core library
baseline. The core `yolo_cpp` target stays renderer-agnostic; OpenCV is only
pulled in by the `opencv` feature, which adds these example executables.

```bash
mcpp build --features opencv
```

Run detect with saved output:

```bash
mcpp run detect_opencv_viz --features opencv -- \
  /path/to/yolov8n.onnx \
  examples/assets/detect_demo.jpg \
  test1.detect.jpg
```

Run pose with saved output:

```bash
mcpp run pose_opencv_viz --features opencv -- \
  /path/to/yolov8n-pose.onnx \
  examples/assets/pose_demo.jpg \
  test2.pose.jpg
```

These examples load `jpg` / `png` directly and save annotated output images.

Example outputs:

![Detect OpenCV Example](docs/images/examples/detect_opencv_viz_test1.jpg)

![Pose OpenCV Example](docs/images/examples/pose_opencv_viz_test2.jpg)

The source layout and helper split for both routes is summarized in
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
