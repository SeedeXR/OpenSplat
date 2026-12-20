// Unit tests for src/common/cv_utils.cpp (tensor <-> cv::Mat conversions)
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include <torch/torch.h>
#include "cv_utils.hpp"

TEST_CASE("imageToTensor . tensorToImage roundtrips a float HxWx3 image (within 1/255)") {
    torch::manual_seed(0);
    torch::Tensor t = torch::rand({16, 16, 3});  // float in [0,1], HWC
    cv::Mat img = tensorToImage(t);
    CHECK(img.rows == 16);
    CHECK(img.cols == 16);
    CHECK(img.channels() == 3);
    torch::Tensor back = toUnitFloat(imageToTensor(img));
    CHECK(back.sizes() == t.sizes());
    // tensorToImage truncates to uint8, so tolerance ~ 1/255.
    CHECK(torch::allclose(back, t, /*rtol=*/0.0, /*atol=*/0.02));
}

TEST_CASE("imageToTensor: owning uint8 HWC, no normalization") {
    torch::Tensor t = torch::rand({12, 10, 3});
    cv::Mat img = tensorToImage(t);              // CV_8UC3
    torch::Tensor u8 = imageToTensor(img);
    CHECK(u8.dtype() == torch::kUInt8);
    CHECK(u8.sizes() == torch::IntArrayRef({12, 10, 3}));
    // Must own its memory (survives the cv::Mat going away) -- mutate the Mat, tensor unchanged.
    int64_t before = u8.sum().item<int64_t>();
    img.setTo(cv::Scalar(0, 0, 0));
    CHECK(u8.sum().item<int64_t>() == before);
}

TEST_CASE("tensorToImage accepts uint8 input bit-exactly") {
    torch::Tensor u8 = torch::randint(0, 256, {8, 8, 3}, torch::kUInt8);
    CHECK(torch::equal(imageToTensor(tensorToImage(u8)), u8));
}

TEST_CASE("toUnitFloat: uint8 -> [0,1] float, float passes through") {
    torch::Tensor u8 = torch::tensor({0, 255, 51}, torch::kUInt8);
    torch::Tensor f = toUnitFloat(u8);
    CHECK(f.dtype() == torch::kFloat32);
    CHECK(torch::allclose(f, torch::tensor({0.0f, 1.0f, 0.2f}), 0.0, 1e-6));
    torch::Tensor already = torch::rand({4});
    CHECK(toUnitFloat(already).data_ptr() == already.data_ptr());
}

TEST_CASE("tensorToImage rejects non-3-channel input") {
    torch::Tensor gray = torch::rand({8, 8, 1});
    CHECK_THROWS(tensorToImage(gray));
}
