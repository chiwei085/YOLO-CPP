# Build Notes

This document describes the current ONNX Runtime build baseline for YOLO-CPP.

## CPU Baseline

The project is built with [mcpp](https://github.com/mcpp-community/mcpp); the
manifest is [`mcpp.toml`](../mcpp.toml).

```bash
mcpp build
mcpp test
```

ONNX Runtime comes from the mcpp index as `compat.onnxruntime` 1.25.1, the
official prebuilt CPU SDK (shared library). Its headers are included as
`<onnxruntime_cxx_api.h>`.

## Why Shared ORT Is The Baseline

This repo previously hit duplicate ONNX schema-registration failures when using
static package shapes. The official shared SDK avoids the bad final-link shape
that pulled standalone ONNX archives into the executable.

## CUDA

There is no GPU ONNX Runtime package in the mcpp index yet, so the mcpp build
is CPU-only. Requesting the `cuda` or `tensorrt` provider returns an
unsupported-provider error.

## Optional OpenCV Examples

`mcpp build --features opencv` pulls `opencv.opencv` 5.0.0 (built from source)
and adds `detect_opencv_viz` and `pose_opencv_viz`.
