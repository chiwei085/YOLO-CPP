# Examples

`examples/` is organized by demonstration route, not by internal layering.

## Routes

- `detect_image.cpp`, `classify_image.cpp`
  Minimal end-to-end examples: read a `jpg` / `png` with the library's own
  `yolo::load_image`, run, print the results. No extra dependency.
- `visualize_image.cpp`
  Runs any supported model, draws the result with `yolo::draw` and saves it
  with `yolo::save_image`.
- `consumer/`
  A separate project that uses the library as a dependency, with both an
  `mcpp.toml` and a `CMakeLists.txt` (for the prebuilt SDK). Start here when
  adding yolo_cpp to your own project.
- `assets/`
  Demo input images used by the example commands in the top-level README.
- `support/cli.hpp`
  Error printing shared by the examples.

Class names shown by every example come from the model file; a model without
names shows `class <id>`.
