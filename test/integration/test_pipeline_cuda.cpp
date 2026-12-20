// CUDA integration test: drives the real GPU training pipeline end-to-end
// (ImagePipeline -> ProjectGaussians -> SphericalHarmonics -> RasterizeGaussians
// CUDA kernels + the gaussian model + the --max-gaussians budget).
//
// Compiled with USE_CUDA and linked against the CUDA `gsplat` library, so it
// only exists in a CUDA build. It is DOUBLY gated at runtime: skips cleanly if
// no CUDA device is present (e.g. a GitHub-hosted runner) or no test scene is
// available (env OPENSPLAT_TEST_DATA, default ./data/db/drjohnson).
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
// Torch/model headers pull in glog, which #defines its own CHECK macro. Include
// them FIRST, then undef CHECK so doctest's CHECK (not glog's LOG(FATAL)) is used.
#include <torch/torch.h>
#include <cmath>
#include "train_short.hpp"
#ifdef CHECK
#undef CHECK
#endif
#include <doctest/doctest.h>

TEST_CASE("cuda: training runs on GPU and produces a finite loss (data-gated)") {
    if (!torch::cuda::is_available()) { MESSAGE("skip: no CUDA device"); return; }
    if (!haveTestScene()) { MESSAGE("skip: no scene at " << testScene()); return; }

    TrainResult r = trainShort(testScene(), torch::kCUDA, 300, /*maxGaussians=*/0);
    CHECK(r.finalGaussians > 0);
    CHECK(std::isfinite(r.finalLoss));
    CHECK(r.finalLoss >= 0.0f);
}

TEST_CASE("cuda: --max-gaussians limits growth (data-gated)") {
    if (!torch::cuda::is_available()) { MESSAGE("skip: no CUDA device"); return; }
    if (!haveTestScene()) { MESSAGE("skip: no scene at " << testScene()); return; }

    TrainResult uncapped = trainShort(testScene(), torch::kCUDA, 300, 0);
    if (uncapped.finalGaussians - uncapped.initialGaussians < 1000) {
        MESSAGE("skipping cap check: uncapped growth too small to be meaningful");
        return;
    }
    // A budget at the initial count blocks growth at every refine where the count is at/above it.
    // Upstream's cap is soft once pruning frees budget (0 < budget < requested adds the whole
    // request), so only assert it constrains growth relative to the uncapped run.
    TrainResult capped = trainShort(testScene(), torch::kCUDA, 300, (int)uncapped.initialGaussians);
    CHECK(std::isfinite(capped.finalLoss));
    CHECK(capped.finalGaussians < uncapped.finalGaussians);
}
