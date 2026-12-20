// Unit tests for src/render/ssim.cpp: fused (1-w)*L1 + w*DSSIM loss, dispatched to the
// gsplat-cpu kernel for CPU tensors. Images are HxWx3; gt may be uint8 or float [0,1].
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include <torch/torch.h>
#include "ssim.hpp"

static torch::Tensor noMask() { return torch::empty({0}); }

TEST_CASE("loss of an image with itself is 0") {
    torch::manual_seed(0);
    torch::Tensor img = torch::rand({32, 32, 3});
    CHECK(fusedL1SsimLossValue(img, img, 0.2f).item<float>() == doctest::Approx(0.0).epsilon(1e-4));
}

TEST_CASE("loss of dissimilar images is large and symmetric") {
    torch::manual_seed(1);
    torch::Tensor a = torch::rand({24, 24, 3});
    torch::Tensor b = torch::rand({24, 24, 3});
    float lab = fusedL1SsimLossValue(a, b, 0.2f).item<float>();
    float lba = fusedL1SsimLossValue(b, a, 0.2f).item<float>();
    CHECK(lab > 0.1f);
    CHECK(lab == doctest::Approx(lba).epsilon(0.001));
}

TEST_CASE("ssimWeight=0 reduces to the mean L1 difference") {
    torch::manual_seed(2);
    torch::Tensor a = torch::rand({16, 16, 3});
    torch::Tensor b = torch::rand({16, 16, 3});
    float l = fusedL1SsimLossValue(a, b, 0.0f).item<float>();
    CHECK(l == doctest::Approx(torch::abs(a - b).mean().item<float>()).epsilon(1e-3));
}

TEST_CASE("uint8 gt gives the same loss as float gt/255") {
    torch::manual_seed(3);
    torch::Tensor rgb = torch::rand({20, 20, 3});
    torch::Tensor gtU8 = torch::randint(0, 256, {20, 20, 3}, torch::kUInt8);
    torch::Tensor gtF = gtU8.to(torch::kFloat32) / 255.0f;
    CHECK(fusedL1SsimLossValue(rgb, gtU8, 0.2f).item<float>()
          == doctest::Approx(fusedL1SsimLossValue(rgb, gtF, 0.2f).item<float>()).epsilon(1e-4));
}

TEST_CASE("autograd: gradient is finite and points toward gt") {
    torch::manual_seed(4);
    torch::Tensor gt = torch::rand({16, 16, 3});
    torch::Tensor rgb = (gt + 0.1f).clamp(0, 1).detach().requires_grad_();
    torch::Tensor loss = fusedL1SsimLoss(rgb, gt, noMask(), 0.2f, true);
    loss.backward();
    REQUIRE(rgb.grad().defined());
    CHECK(torch::isfinite(rgb.grad()).all().item<bool>());
    // One small step against the gradient must reduce the loss.
    torch::Tensor stepped = (rgb - 0.01f * rgb.grad() / rgb.grad().abs().max()).detach();
    CHECK(fusedL1SsimLossValue(stepped, gt, 0.2f).item<float>() < loss.item<float>());
}
