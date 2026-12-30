// sherpa-onnx/csrc/zipvoice-cpu-ops-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/zipvoice-cpu-ops.h"

#include <cmath>
#include <cstddef>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#if defined(SHERPA_ONNX_ZIPVOICE_AVX2) || defined(SHERPA_ONNX_ZIPVOICE_NEON)
namespace sherpa_onnx::zipvoice {

template <bool IsLeft>
static void CheckSwoosh(double shift, double bias) {
  using Kernel = SwooshKernel<IsLeft>;
  // Include interval endpoints, values that overflow expf, and a scalar tail.
  std::vector<float> x(32771);
  std::vector<float> y(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    x[i] = static_cast<float>(i) / 512 - 32;
  }
  x[0] = -120;
  x[1] = 120;
  // Exercise different polynomial columns within a single SIMD vector.
  for (size_t i = 0; i < 8; ++i) {
    x[8 + i] = static_cast<float>(shift + 2 * i + 0.25);
  }
  typename Kernel::Block block{x.data(), y.data(), x.size()};
  for (size_t i = 0; i * Kernel::kBlockSize < x.size(); ++i) {
    Kernel::Run(&block, i);
  }

  for (size_t i = 0; i < x.size(); ++i) {
    double ref = std::log1p(std::exp(x[i] - shift)) - 0.08 * x[i] - bias;
    ASSERT_NEAR(y[i], ref, 5e-7 + 2e-7 * std::abs(ref)) << x[i];
  }
}

TEST(ZipvoiceCpuOps, Swoosh) {
  if (!HasCpuKernels()) {
    GTEST_SKIP();
  }
  CheckSwoosh<true>(4, 0.035);
  CheckSwoosh<false>(1, 0.313261687);
}

TEST(ZipvoiceCpuOps, RelativeShiftAdd) {
  if (!HasCpuKernels()) {
    GTEST_SKIP();
  }
  for (size_t t : {1, 7, 32, 71}) {
    const size_t rows = 4 * t;
    std::vector<float> scores(rows * t);
    std::vector<float> pos(rows * (2 * t - 1));
    std::vector<float> output(scores.size());
    std::iota(scores.begin(), scores.end(), 1.0f);
    std::iota(pos.begin(), pos.end(), 0.0f);
    RelativeShiftAddKernel::Block block{scores.data(), pos.data(),
                                        output.data(), t};
    for (size_t i = 0; i < rows; ++i) {
      RelativeShiftAddKernel::Run(&block, i);
      for (size_t j = 0; j < t; ++j) {
        size_t col = j + t - 1 - i % t;
        EXPECT_EQ(output[i * t + j],
                  scores[i * t + j] + pos[i * (2 * t - 1) + col]);
      }
    }
  }
}

}  // namespace sherpa_onnx::zipvoice
#endif
