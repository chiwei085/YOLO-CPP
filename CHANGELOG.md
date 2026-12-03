# Changelog

## v0.2.0

Faster at run time and at compile time, and closer to what Ultralytics does in
Python.

### Performance

Median of 40 runs, release build, CPU (i7-14700K), `yolov8n` models. Reproduce
with `mcpp run yolo_cpp_bench -- <task> <model.onnx> <image.ppm>`.

End to end (`Pipeline::run`), in ms:

| Task     | 768x576 before | after | 1920x1080 before | after |
| -------- | -------------: | ----: | ---------------: | ----: |
| detect   |           22.1 |  15.7 |             21.9 |  15.8 |
| classify |            6.9 |   2.4 |             20.6 |   4.0 |
| seg      |           39.4 |  23.3 |             43.3 |  26.9 |
| pose     |           23.2 |  15.0 |             22.8 |  15.0 |
| obb      |           57.5 |  33.1 |             47.0 |  33.9 |

What is left is almost entirely ONNX Runtime inference, which runs at the speed
of the Python `onnxruntime` package on the same machine.

- **Preprocessing is 5-6x faster.** Letterbox to 640x640 went from 9-11 ms to
  1.5-1.8 ms, to 1024x1024 from 18-23 ms to 3.5 ms, and classification
  preprocessing of a 1080p image from 20 ms to 3.4 ms. Images are resampled in
  8 bits and normalized through a lookup table; the classification resize only
  computes the pixels that survive the center crop.
- **Segmentation postprocessing is 4x faster** (15 ms to 3.4 ms on a 1080p
  image): mask logits are computed only for the part of the prototype tensor
  an instance's box covers.
- **Pipeline creation loads the model once** instead of two to four times:
  55-124 ms down to 33-43 ms.
- Decoders read output tensors in place instead of copying them, pick the best
  class one channel at a time, and skip proposals below the confidence
  threshold before decoding their keypoints or mask coefficients.

### Compile time

- Each test directory is compiled as one translation unit (`tests/*/all.cpp`):
  43 test compiles became 4, and the compile time of the test sources fell
  from 36.6 s to 5.9 s of CPU. All of the repo's own sources: 59.0 s to 31.1 s.
  A clean `mcpp test --cache off`, which also builds Catch2, went from 154 to
  111 CPU-seconds.

### Behavior: closer to Ultralytics

- **Letterbox preprocessing now reproduces Ultralytics `LetterBox` exactly.**
  The resize is bit-identical to `cv2.resize(..., INTER_LINEAR)` and the
  resized size is rounded as Python rounds it. Model inputs match Ultralytics
  to float precision (max difference 5e-10, previously about 3e-3), so scores and
  boxes differ slightly from v0.1.2 and agree with Python more closely.
- The segmentation, pose and OBB debug comparisons against Ultralytics now
  pass every stage. The pose and OBB runners compare against the real
  `LetterBox` rather than a re-implementation of the old C++ resize; the OBB
  runner's reading of rotated-NMS rows was fixed; dump tools print floats with
  round-trip precision.

### Build

- The project is built with [mcpp](https://github.com/mcpp-community/mcpp)
  (`mcpp build`, `mcpp test`); CMake presets and the vcpkg manifest are gone.
- Builds are CPU-only. The CUDA and TensorRT provider branches, which were
  never built or tested, were removed.
- New `yolo_cpp_bench` tool for timing a pipeline's stages.

### Internal

- The five task runtimes share one `TaskRuntime` template, and `Pipeline` holds
  a single type-erased runner.
- Geometry, NMS and JSON-dump helpers duplicated across tasks, tools and the
  parity scripts were merged.
