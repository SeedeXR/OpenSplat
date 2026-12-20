// Integration tests: modules wired together. Built with the CPU rasterizer backend.
//
// The PLY roundtrip needs no external data. The dataset-loading case is DATA-GATED: it runs
// only when a COLMAP scene is available (env OPENSPLAT_TEST_DATA, or ./data/db/drjohnson from
// scripts/fetch_test_data.sh) and skips gracefully otherwise.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
// Torch/model headers pull in glog, which #defines its own CHECK macro. Include
// them FIRST, then undef CHECK so doctest's CHECK is used.
#include <torch/torch.h>
#include <cmath>
#include "train_short.hpp"
#ifdef CHECK
#undef CHECK
#endif
#include <doctest/doctest.h>

namespace fs = std::filesystem;

TEST_CASE("pipeline: load a COLMAP scene into InputData (data-gated)") {
    if (!haveTestScene()) {
        MESSAGE("skipping: no COLMAP scene at '" << testScene()
                << "'. Run scripts/fetch_test_data.sh or set OPENSPLAT_TEST_DATA.");
        return;
    }

    InputData data = inputDataFromX(testScene());
    CHECK(data.cameras.size() > 0);
    CHECK(data.points.xyz.size(0) > 0);
    CHECK(data.points.xyz.size(1) == 3);
    CHECK(data.scale > 0.0f);
    for (const Camera &cam : data.cameras) {
        REQUIRE(cam.camToWorld.numel() == 16);
    }
}

TEST_CASE("pipeline: ImageStore + ImagePipeline + Model train on CPU (data-gated)") {
    if (!haveTestScene()) { MESSAGE("skipping: no COLMAP scene at '" << testScene() << "'"); return; }

    // 60 steps, refine at 20/40: exercises forward/backward, multi-view scoring and densify/prune.
    TrainResult r = trainShort(testScene(), torch::kCPU, 60, /*maxGaussians=*/0, /*downscale=*/8.0f, /*maxCams=*/4);
    CHECK(r.initialGaussians > 0);
    CHECK(r.finalGaussians > 0);
    CHECK(std::isfinite(r.finalLoss));
    CHECK(r.finalLoss >= 0.0f);
}
