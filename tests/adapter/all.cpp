// One translation unit for the whole program: the test headers are parsed
// once instead of once per file. List every test_*.cpp here (CI checks).
#include "test_task_hard_constraint.cpp"  // NOLINT(bugprone-suspicious-include)
#include "test_ultralytics_classify_probe.cpp"  // NOLINT(bugprone-suspicious-include)
#include "test_ultralytics_detect_probe.cpp"  // NOLINT(bugprone-suspicious-include)
#include "test_ultralytics_obb_binding_contract.cpp"  // NOLINT(bugprone-suspicious-include)
#include "test_ultralytics_pose_binding_contract.cpp"  // NOLINT(bugprone-suspicious-include)
#include "test_ultralytics_seg_binding_contract.cpp"  // NOLINT(bugprone-suspicious-include)
