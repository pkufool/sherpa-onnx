// sherpa-onnx/csrc/zipvoice-cpu-ops-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/zipvoice-cpu-ops.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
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

#if defined(SHERPA_ONNX_ZIPVOICE_SME)
TEST(ZipvoiceCpuOps, PackedLinear) {
  if (!HasPackedLinear()) {
    GTEST_SKIP();
  }

  // Use the same test vectors on each run.
  std::mt19937 rng(42);  // NOLINT(bugprone-random-generator-seed)

  // Include partial row, column and input panels, and the largest input width.
  for (size_t k : {48, 512, 1920}) {
    size_t n = 48;
    std::vector<int8_t> weight(k * n);
    std::vector<int8_t> packed(k * n);
    std::vector<int32_t> sums(n);
    std::vector<float> bias(n);
    for (size_t j = 0; j < n; ++j) {
      bias[j] = static_cast<float>(j) / 32;
      for (size_t l = 0; l < k; ++l) {
        int8_t w = static_cast<int32_t>(rng() % 256) - 128;
        weight[l * n + j] = w;
        sums[j] += w;
        // [N/16, K/4, 16, 4]
        packed[((j / 16 * (k / 4) + l / 4) * 16 + j % 16) * 4 + l % 4] = w;
      }
    }

    for (size_t rows : {1, 16, 31, 32, 49}) {
      std::vector<uint8_t> x(rows * k);
      for (auto &v : x) {
        v = rng() % 256;
      }
      std::vector<float> y(rows * n);
      PackedLinearKernel::Block block{
          x.data(),    packed.data(), 137,  0.00013f, bias.data(),
          sums.data(), y.data(),      rows, k,        n};
      for (size_t i = 0; i < (rows + 31) / 32; ++i) {
        PackedLinearKernel::Run(&block, i);
      }
      for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < n; ++j) {
          int32_t sum = 0;
          for (size_t l = 0; l < k; ++l) {
            sum += (x[i * k + l] - block.zero) * weight[l * n + j];
          }
          float scaled = sum * block.scale;
          EXPECT_EQ(y[i * n + j], scaled + bias[j]);
        }
      }
    }
  }
}
#endif

}  // namespace sherpa_onnx::zipvoice
#endif
