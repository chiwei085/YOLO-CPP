// One translation unit for the whole program: the test headers are parsed
// once instead of once per file. List every test_*.cpp here (CI checks).
#include <catch2/catch_test_macros.hpp>

#include <filesystem>

#include "test_classify_pipeline.cpp"  // NOLINT(bugprone-suspicious-include)
#include "test_detect_pipeline.cpp"    // NOLINT(bugprone-suspicious-include)
#include "test_obb_pipeline.cpp"       // NOLINT(bugprone-suspicious-include)
#include "test_pose_pipeline.cpp"      // NOLINT(bugprone-suspicious-include)
#include "test_run_raw_guards.cpp"     // NOLINT(bugprone-suspicious-include)
#include "test_segment_pipeline.cpp"   // NOLINT(bugprone-suspicious-include)

// The pipeline tests skip without their models, and a program whose every
// test is skipped counts as failed. This one always runs and says what to do.
TEST_CASE("test models are available", "[integration]") {
    if (!std::filesystem::exists(yolo::test::detect_model_path)) {
        WARN(
            "Test models are missing, so the pipeline tests are skipped. "
            "Download them with tools/fetch_models.sh");
    }
    SUCCEED();
}
