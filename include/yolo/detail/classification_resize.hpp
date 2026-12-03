#pragma once

#include "yolo/detail/image_preprocess.hpp"
#include "yolo/detail/image_resize.hpp"

namespace yolo::detail
{

// Antialiased bilinear resize as Pillow does it (what torchvision's Resize
// applies in Ultralytics' classification transforms), in the policy's output
// channel order. Returns `region` of the image resized to `resized_size`,
// computing nothing outside it.
[[nodiscard]] ByteImage resize_classification_region(
    const ImageView& image, const PreprocessPolicy& policy, Size2i resized_size,
    RectI region);

// The whole resized image as floats, for tests and traces.
[[nodiscard]] Result<ImageDebugBuffer> resize_classification_image(
    const ImageView& image, const PreprocessPolicy& policy,
    Size2i resized_size);

}  // namespace yolo::detail
