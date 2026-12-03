#include <catch2/catch_test_macros.hpp>

#include <filesystem>

#include "../test_utils.hpp"
#include "yolo/facade.hpp"

namespace
{

TEST_CASE("run_raw surfaces preprocess guard failures on empty image",
          "[integration][raw]") {
    auto pipeline_result = yolo::create_pipeline(yolo::ModelSpec{
        .path = yolo::test::detect_model_path,
        .task = yolo::TaskKind::detect,
    });
    // Only a missing asset skips; a model that fails to load is a failure.
    if (!std::filesystem::exists(yolo::test::detect_model_path)) {
        SKIP("model asset is missing");
    }
    REQUIRE(pipeline_result.ok());

    const auto raw = (*pipeline_result.value)->run_raw(yolo::ImageView{});

    CHECK_FALSE(raw.ok());
    CHECK(raw.error.code == yolo::ErrorCode::invalid_argument);
    CHECK(raw.outputs.empty());
}

}  // namespace
