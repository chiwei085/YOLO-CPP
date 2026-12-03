// One translation unit for the whole program: the test headers are parsed
// once instead of once per file. List every test_*.cpp here (CI checks).
#include "test_classify_pipeline.cpp"  // NOLINT(bugprone-suspicious-include)
#include "test_detect_pipeline.cpp"    // NOLINT(bugprone-suspicious-include)
#include "test_obb_pipeline.cpp"       // NOLINT(bugprone-suspicious-include)
#include "test_pose_pipeline.cpp"      // NOLINT(bugprone-suspicious-include)
#include "test_run_raw_guards.cpp"     // NOLINT(bugprone-suspicious-include)
#include "test_segment_pipeline.cpp"   // NOLINT(bugprone-suspicious-include)
