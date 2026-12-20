// Shared by the integration tests: a scaled-down copy of the training loop in
// src/app/opensplat.cpp (InputData -> ImageStore -> ImagePipeline -> Model).
// Include AFTER torch/model headers and BEFORE doctest (glog CHECK clash, see callers).
#ifndef OPENSPLAT_TEST_TRAIN_SHORT_HPP
#define OPENSPLAT_TEST_TRAIN_SHORT_HPP

#include <cstdlib>
#include <filesystem>
#include <numeric>
#include <string>
#include "input_data.hpp"
#include "image_store.hpp"
#include "image_pipeline.hpp"
#include "model.hpp"
#include "utils.hpp"

inline std::string testScene() {
    if (const char *e = std::getenv("OPENSPLAT_TEST_DATA")) return e;
    return "data/db/drjohnson";  // default from scripts/fetch_test_data.sh
}

inline bool haveTestScene() {
    return std::filesystem::exists(std::filesystem::path(testScene()) / "sparse");
}

struct TrainResult {
    long long initialGaussians = 0;
    long long finalGaussians = 0;
    float finalLoss = 0.0f;
};

// Densifies every 20 steps from step 20 until numIters, on at most maxCams images
// downscaled by `downscale`, so a few dozen steps exercise the full refine path.
inline TrainResult trainShort(const std::string &scene, const torch::Device &device, int numIters,
                              int maxGaussians, float downscale = 4.0f, size_t maxCams = 8) {
    InputData inputData = inputDataFromX(scene);
    if (inputData.cameras.size() > maxCams) inputData.cameras.resize(maxCams);

    ImageStore store(256ull << 20, std::filesystem::temp_directory_path());
    store.prepare(inputData.cameras, downscale, /*numDownscales=*/0);
    std::vector<Camera> cams = inputData.cameras;

    Model model(inputData, cams.size(),
                /*numDownscales=*/0, /*resolutionSchedule=*/3000, /*shDegree=*/3, /*shDegreeInterval=*/1000,
                /*refineEvery=*/20, /*densifyFrom=*/20, /*densifyUntil=*/numIters, maxGaussians,
                /*lossThresh=*/0.1f, numIters, /*keepCrs=*/false, device);
    model.trainCams = &cams;
    ImagePipeline images(store, device, 2);
    model.images = &images;

    TrainResult r;
    r.initialGaussians = model.means.size(0);

    std::vector<size_t> idx(cams.size());
    std::iota(idx.begin(), idx.end(), 0);
    InfiniteRandomIterator<size_t> camsIter(idx);
    for (int step = 1; step <= numIters; step++) {
        Camera &cam = cams[camsIter.next()];
        torch::Tensor rgb = model.forward(cam, step);
        FrameLease frame = images.acquire(cam, model.getDownscaleFactor(step));
        torch::Tensor gt = frame->image;
        torch::Tensor mask = frame->mask;
        torch::Tensor loss = model.mainLoss(rgb, gt, mask, 0.2f);
        loss.backward();
        frame.reset();
        r.finalLoss = loss.item<float>();
        model.afterTrain(step);
        model.optimizerStepCadence(step);
        model.schedulersStep(step);
    }
    r.finalGaussians = model.means.size(0);
    return r;
}

#endif
