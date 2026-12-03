// One translation unit for the whole program: the test headers are parsed
// once instead of once per file. List every test_*.cpp here (CI checks).
#include "test_classification_center_crop_geometry.cpp"  // NOLINT(bugprone-suspicious-include)
#include "test_classification_preprocess_contract.cpp"  // NOLINT(bugprone-suspicious-include)
#include "test_classification_resize_geometry.cpp"  // NOLINT(bugprone-suspicious-include)
#include "test_classification_semantics.cpp"  // NOLINT(bugprone-suspicious-include)
#include "test_image_preprocess.cpp"  // NOLINT(bugprone-suspicious-include)
#include "test_image_resize.cpp"      // NOLINT(bugprone-suspicious-include)
#include "test_pipeline_info.cpp"     // NOLINT(bugprone-suspicious-include)
#include "test_task_common_input_selection.cpp"  // NOLINT(bugprone-suspicious-include)
#include "test_task_common_metadata.cpp"  // NOLINT(bugprone-suspicious-include)
#include "test_task_common_provider.cpp"  // NOLINT(bugprone-suspicious-include)
#include "test_task_common_shape_validation.cpp"  // NOLINT(bugprone-suspicious-include)
#include "test_tensor_utils.cpp"  // NOLINT(bugprone-suspicious-include)
