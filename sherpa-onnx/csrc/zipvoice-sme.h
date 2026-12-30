// sherpa-onnx/csrc/zipvoice-sme.h
//
// Copyright (c)  2026  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_ZIPVOICE_SME_H_
#define SHERPA_ONNX_CSRC_ZIPVOICE_SME_H_

#include <arm_sme.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "onnxruntime_cxx_api.h"  // NOLINT

namespace sherpa_onnx::zipvoice {

__attribute__((target("sme"))) inline bool Has512BitVectors() {
  return svcntsw() == 16;
}

inline bool HasPackedLinear() { return __arm_has_sme() && Has512BitVectors(); }

struct PackedLinearKernel {
  struct Block {
    const uint8_t *input;
    const int8_t *weight;
    int32_t zero;
    float scale;
    const float *bias;
    const int32_t *sums;
    float *output;
    size_t rows;
    size_t k;
    size_t n;
  };

  // Largest input projection in the distill decoder. Limit per-worker scratch.
  static constexpr int64_t kMaxChannels = 1920;

  OrtStatus *ComputeV2(OrtKernelContext *ctx) {
    Ort::KernelContext context(ctx);
    auto x = context.GetInput(0);
    auto w = context.GetInput(1);
    auto zero = context.GetInput(2);
    auto scale = context.GetInput(3);
    auto bias = context.GetInput(4);
    auto sums = context.GetInput(5);
    auto info = x.GetTensorTypeAndShapeInfo();
    auto shape = info.GetShape();
    auto packed = w.GetTensorTypeAndShapeInfo().GetShape();
    if (shape.empty() || shape.back() <= 0 || shape.back() > kMaxChannels ||
        shape.back() % 4 || packed.size() != 4 || packed[0] <= 0 ||
        packed[0] > kMaxChannels / 16 || packed[1] != shape.back() / 4 ||
        packed[2] != 16 || packed[3] != 4) {
      return Ort::GetApi().CreateStatus(
          ORT_INVALID_ARGUMENT,
          "PackedLinear expects [...,K] and [N/16,K/4,16,4] with K,N <= 1920");
    }

    std::vector<int64_t> channels{packed[0] * 16};
    if (zero.GetTensorTypeAndShapeInfo().GetElementCount() != 1 ||
        scale.GetTensorTypeAndShapeInfo().GetElementCount() != 1 ||
        bias.GetTensorTypeAndShapeInfo().GetShape() != channels ||
        sums.GetTensorTypeAndShapeInfo().GetShape() != channels) {
      return Ort::GetApi().CreateStatus(
          ORT_INVALID_ARGUMENT,
          "PackedLinear expects scalar zero and scale, [N] bias and sums");
    }

    size_t k = shape.back();
    size_t n = channels.front();
    shape.back() = n;
    auto y = context.GetOutput(0, shape);
    Block block{x.GetTensorData<uint8_t>(),
                w.GetTensorData<int8_t>(),
                *zero.GetTensorData<uint8_t>(),
                *scale.GetTensorData<float>(),
                bias.GetTensorData<float>(),
                sums.GetTensorData<int32_t>(),
                y.GetTensorMutableData<float>(),
                info.GetElementCount() / k,
                k,
                n};
    if (block.rows > 0) {
      context.ParallelFor(Run, (block.rows + 31) / 32, 0, &block);
    }
    return nullptr;
  }

  template <uint64_t Tile>
  __attribute__((target("sme"))) static void Store(
      const Block &b, size_t i, size_t j) __arm_streaming __arm_in("za") {
    auto pg = svptrue_b32();
    auto tail = svwhilelt_b32_u64(j + 16, b.n);
    // Subtract the activation zero point times each column sum before scaling.
    auto offset0 = svmul_n_s32_x(pg, svld1_s32(pg, b.sums + j), b.zero);
    auto offset1 = svmul_n_s32_x(pg, svld1_s32(tail, b.sums + j + 16), b.zero);
    auto bias0 = svld1_f32(pg, b.bias + j);
    auto bias1 = svld1_f32(tail, b.bias + j + 16);
    for (size_t r = 0; r < 16 && i + r < b.rows; ++r) {
      auto x = svread_hor_za32_s32_m(svdup_s32(0), pg, Tile, r);
      auto y = svread_hor_za32_s32_m(svdup_s32(0), pg, Tile + 1, r);
      auto dot0 = svcvt_f32_s32_x(pg, svsub_s32_x(pg, x, offset0));
      auto dot1 = svcvt_f32_s32_x(pg, svsub_s32_x(pg, y, offset1));
      float *dst = b.output + (i + r) * b.n + j;
      svst1_f32(pg, dst,
                svadd_f32_x(pg, svmul_n_f32_x(pg, dot0, b.scale), bias0));
      svst1_f32(tail, dst + 16,
                svadd_f32_x(pg, svmul_n_f32_x(pg, dot1, b.scale), bias1));
    }
  }

  __attribute__((target("sme"))) __arm_new(
      "za") __arm_locally_streaming static void Run(void *data, size_t index) {
    const auto &b = *static_cast<const Block *>(data);
    size_t i = index * 32;
    size_t k = b.k;
    alignas(64) uint8_t packed[32 * kMaxChannels];
    auto pg = svptrue_b8();
    // Transpose 4-byte groups into two adjacent 16-row panels. Duplicate the
    // first row for padding. Store only writes the valid rows of the last tile.
    for (size_t l = 0; l < k; l += 64) {
      auto mask = svwhilelt_b8_u64(l, k);
      for (size_t r = 0; r < 16; ++r) {
        size_t top = i + r < b.rows ? i + r : i;
        size_t bottom = i + r + 16 < b.rows ? i + r + 16 : i;
        svld1_hor_za32(0, r, mask, b.input + top * k + l);
        svld1_hor_za32(1, r, mask, b.input + bottom * k + l);
      }
      for (size_t r = 0; r < 16; ++r) {
        svst1_ver_za32(0, r, pg, packed + l * 32 + r * 128);
        svst1_ver_za32(1, r, pg, packed + l * 32 + r * 128 + 64);
      }
    }

    for (size_t j = 0; j < b.n; j += 32) {
      auto left = b.weight + j * k;
      auto right = j + 16 < b.n ? left + 16 * k : left;
      svzero_za();
      // Each outer product adds four uint8 x int8 products to a 16x16 tile.
      for (size_t l = 0; l < k; l += 4) {
        auto x = svld1_u8(pg, packed + l * 32);
        auto y = svld1_u8(pg, packed + l * 32 + 64);
        auto w = svld1_s8(pg, left + l * 16);
        auto v = svld1_s8(pg, right + l * 16);
        svusmopa_za32_u8_m(0, pg, pg, x, w);
        svusmopa_za32_u8_m(1, pg, pg, x, v);
        svusmopa_za32_u8_m(2, pg, pg, y, w);
        svusmopa_za32_u8_m(3, pg, pg, y, v);
      }

      Store<0>(b, i, j);
      Store<2>(b, i + 16, j);
    }
  }
};

struct PackedLinearOp
    : Ort::CustomOpBase<PackedLinearOp, PackedLinearKernel, true> {
  OrtStatus *CreateKernelV2(const OrtApi &, const OrtKernelInfo *,
                            void **out) const {
    *out = new PackedLinearKernel();
    return nullptr;
  }

  const char *GetName() const { return "PackedLinear"; }
  size_t GetInputTypeCount() const { return 6; }
  size_t GetOutputTypeCount() const { return 1; }

  ONNXTensorElementDataType GetInputType(size_t i) const {
    static constexpr ONNXTensorElementDataType kTypes[] = {
        ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32};
    return kTypes[i];
  }

  ONNXTensorElementDataType GetOutputType(size_t) const {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }
};

}  // namespace sherpa_onnx::zipvoice

#endif  // SHERPA_ONNX_CSRC_ZIPVOICE_SME_H_
