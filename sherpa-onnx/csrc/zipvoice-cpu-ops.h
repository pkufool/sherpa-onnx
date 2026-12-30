// sherpa-onnx/csrc/zipvoice-cpu-ops.h
//
// Copyright (c)  2026  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_ZIPVOICE_CPU_OPS_H_
#define SHERPA_ONNX_CSRC_ZIPVOICE_CPU_OPS_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "onnxruntime_cxx_api.h"  // NOLINT

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#if defined(__linux__) && defined(__x86_64__) && !defined(__ANDROID__) && \
    (defined(__GNUC__) || defined(__clang__)) && ORT_API_VERSION >= 17
#include <immintrin.h>
#define SHERPA_ONNX_ZIPVOICE_AVX2 1
#elif defined(__APPLE__) && TARGET_OS_OSX && defined(__aarch64__) && \
    ORT_API_VERSION >= 17
#include <arm_neon.h>
#define SHERPA_ONNX_ZIPVOICE_NEON 1
#if defined(__clang__) && __has_include(<arm_sme.h>) && \
    __has_builtin(__builtin_arm_get_sme_state)
#include "sherpa-onnx/csrc/zipvoice-sme.h"
#define SHERPA_ONNX_ZIPVOICE_SME 1
#endif
#endif

#if defined(SHERPA_ONNX_ZIPVOICE_AVX2) || defined(SHERPA_ONNX_ZIPVOICE_NEON)

namespace sherpa_onnx {
namespace zipvoice {

inline bool HasCpuKernels() {
#if defined(SHERPA_ONNX_ZIPVOICE_AVX2)
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  return true;  // NEON is available on all Apple Silicon Macs.
#endif
}

#if defined(SHERPA_ONNX_ZIPVOICE_NEON)
inline float32x4_t LookupCoefficients(const float *row, uint8x16_t offsets) {
  uint8x16x2_t table = vld1q_u8_x2(reinterpret_cast<const uint8_t *>(row));
  return vreinterpretq_f32_u8(vqtbl2q_u8(table, offsets));
}
#endif

template <bool IsLeft>
struct SwooshKernel {
  OrtStatus *ComputeV2(OrtKernelContext *ctx) {
    Ort::KernelContext context(ctx);
    auto input = context.GetInput(0);
    auto info = input.GetTensorTypeAndShapeInfo();
    auto output = context.GetOutput(0, info.GetShape());
    Block block{input.GetTensorData<float>(),
                output.GetTensorMutableData<float>(), info.GetElementCount()};
    if (block.size <= kBlockSize) {
      Run(&block, 0);
    } else {
      context.ParallelFor(Run, (block.size + kBlockSize - 1) / kBlockSize, 0,
                          &block);
    }
    return nullptr;
  }

  struct Block {
    const float *src;
    float *dst;
    size_t size;
  };

  static constexpr size_t kBlockSize = 4096;
  static constexpr float kShift = IsLeft ? 4.0f : 1.0f;
  static constexpr float kBias = IsLeft ? 0.035f : 0.313261687f;

  // For z = x - shift, softplus(z) = max(z, 0) + log1p(exp(-abs(z))).
  // Approximate the second term on eight intervals of width 2. Column j is
  // the polynomial in t = abs(z) - (2*j+1), highest degree first. Its
  // coefficients are reproducible with numpy.polynomial:
  // Chebyshev.interpolate(lambda t: np.logaddexp(0, -t-2*j-1), 8)
  //     .convert(kind=Polynomial).coef[::-1]
#if defined(SHERPA_ONNX_ZIPVOICE_AVX2)
  __attribute__((target("avx2,fma")))
#endif
  static void Run(void *data, size_t index) {
    alignas(32) static constexpr float kCoeffs[][8] = {
        {1.1281109216e-05f, -1.8817101769e-06f, 3.1663929651e-08f,
         2.0322879860e-08f, 3.0848707940e-09f, 4.2372498122e-10f,
         5.7459371559e-11f, 7.7783768708e-12f},
        {-5.2107177311e-05f, 8.3614895663e-06f, -7.8231753056e-07f,
         -1.7485104910e-07f, -2.5043206087e-08f, -3.4148013233e-09f,
         -4.6261222400e-10f, -6.2616350458e-11f},
        {-6.8941872181e-05f, -6.9700692340e-06f, 7.4462481990e-06f,
         1.2295727446e-06f, 1.7067182846e-07f, 2.3176597323e-08f,
         3.1380536767e-09f, 4.2471580325e-10f},
        {1.0260830398e-03f, -1.5634908335e-04f, -5.0314389660e-05f,
         -7.4853756128e-06f, -1.0258207751e-06f, -1.3906493374e-07f,
         -1.8824702352e-08f, -2.5477253741e-09f},
        {-1.4724332911e-03f, 1.3721406470e-03f, 2.6595169085e-04f,
         3.7718820070e-05f, 5.1370157601e-06f, 6.9581339615e-07f,
         9.4178985408e-08f, 1.2745938994e-08f},
        {-1.5142080789e-02f, -6.8151749314e-03f, -1.0931734594e-03f,
         -1.5142802212e-04f, -2.0558307345e-05f, -2.7834527461e-06f,
         -3.7672113802e-07f, -5.0984060703e-08f},
        {9.8306006471e-02f, 2.2588328921e-02f, 3.3240284486e-03f,
         4.5511058532e-04f, 6.1689673747e-05f, 8.3505712922e-06f,
         1.1301595722e-06f, 1.5295106366e-07f},
        {-2.6894148728e-01f, -4.7425879699e-02f, -6.6928512635e-03f,
         -9.1105112604e-04f, -1.2339456419e-04f, -1.6701420204e-05f,
         -2.2603240745e-06f, -3.0590219668e-07f},
        {3.1326168752e-01f, 4.8587351574e-02f, 6.7153484891e-03f,
         9.1146645377e-04f, 1.2340218972e-04f, 1.6701561318e-05f,
         2.2603268524e-06f, 3.0590227371e-07f},
    };

    const auto &block = *static_cast<const Block *>(data);
    size_t i = index * kBlockSize;
    size_t end = std::min(block.size, i + kBlockSize);
#if defined(SHERPA_ONNX_ZIPVOICE_AVX2)
    for (; i + 8 <= end; i += 8) {
      auto x = _mm256_loadu_ps(block.src + i);
      auto z = _mm256_sub_ps(x, _mm256_set1_ps(kShift));
      // The correction is below 1.2e-7 past 16. Stay within column 7.
      auto u = _mm256_min_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), z),
                             _mm256_set1_ps(15.999999f));
      auto j = _mm256_cvttps_epi32(_mm256_mul_ps(u, _mm256_set1_ps(0.5f)));
      auto center = _mm256_fmadd_ps(_mm256_cvtepi32_ps(j), _mm256_set1_ps(2.0f),
                                    _mm256_set1_ps(1.0f));
      auto t = _mm256_sub_ps(u, center);
      auto p = _mm256_permutevar8x32_ps(_mm256_load_ps(kCoeffs[0]), j);
      for (size_t k = 1; k < sizeof(kCoeffs) / sizeof(kCoeffs[0]); ++k) {
        auto c = _mm256_permutevar8x32_ps(_mm256_load_ps(kCoeffs[k]), j);
        p = _mm256_fmadd_ps(p, t, c);
      }
      auto y = _mm256_add_ps(p, _mm256_max_ps(z, _mm256_setzero_ps()));
      y = _mm256_fnmadd_ps(x, _mm256_set1_ps(0.08f), y);
      _mm256_storeu_ps(block.dst + i, _mm256_sub_ps(y, _mm256_set1_ps(kBias)));
    }
#else
    for (; i + 4 <= end; i += 4) {
      auto x = vld1q_f32(block.src + i);
      auto z = vsubq_f32(x, vdupq_n_f32(kShift));
      auto u = vminq_f32(vabsq_f32(z), vdupq_n_f32(15.999999f));
      auto j = vcvtq_u32_f32(vmulq_n_f32(u, 0.5f));
      auto center = vfmaq_n_f32(vdupq_n_f32(1.0f), vcvtq_f32_u32(j), 2.0f);
      auto t = vsubq_f32(u, center);
      // TBL addresses bytes. Each lane needs offsets 4*j + {0,1,2,3}.
      auto offsets = vreinterpretq_u8_u32(
          vmlaq_n_u32(vdupq_n_u32(0x03020100), j, 0x04040404));
      auto p = LookupCoefficients(kCoeffs[0], offsets);
      for (size_t k = 1; k < sizeof(kCoeffs) / sizeof(kCoeffs[0]); ++k) {
        p = vfmaq_f32(LookupCoefficients(kCoeffs[k], offsets), p, t);
      }
      auto y = vaddq_f32(p, vmaxq_f32(z, vdupq_n_f32(0.0f)));
      y = vfmsq_n_f32(y, x, 0.08f);
      vst1q_f32(block.dst + i, vsubq_f32(y, vdupq_n_f32(kBias)));
    }
#endif
    for (; i < end; ++i) {
      float x = block.src[i];
      float z = x - kShift;
      block.dst[i] = std::max(z, 0.0f) + std::log1p(std::exp(-std::abs(z))) -
                     0.08f * x - kBias;
    }
  }
};

struct RelativeShiftAddKernel {
  OrtStatus *ComputeV2(OrtKernelContext *ctx) {
    Ort::KernelContext context(ctx);
    auto scores = context.GetInput(0);
    auto position = context.GetInput(1);
    auto info = scores.GetTensorTypeAndShapeInfo();
    auto shape = info.GetShape();
    auto relative = position.GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() != 4 || relative.size() != 4 || shape[0] != relative[0] ||
        shape[1] != relative[1] || shape[2] != relative[2] || shape[2] <= 0 ||
        shape[3] != shape[2] || relative[3] - shape[2] != shape[2] - 1) {
      return Ort::GetApi().CreateStatus(
          ORT_INVALID_ARGUMENT,
          "RelativeShiftAdd expects [H,N,T,T] and [H,N,T,2*T-1]");
    }
    auto output = context.GetOutput(0, shape);
    size_t width = static_cast<size_t>(shape[2]);
    size_t rows = info.GetElementCount() / width;
    if (rows > 0) {
      Block block{scores.GetTensorData<float>(),
                  position.GetTensorData<float>(),
                  output.GetTensorMutableData<float>(), width};
      context.ParallelFor(Run, rows, 0, &block);
    }
    return nullptr;
  }

  struct Block {
    const float *scores;
    const float *position;
    float *dst;
    size_t width;
  };

#if defined(SHERPA_ONNX_ZIPVOICE_AVX2)
  __attribute__((target("avx2")))
#endif
  static void Run(void *data, size_t row) {
    const auto &b = *static_cast<const Block *>(data);
    size_t t = b.width;
    // Query i needs the T contiguous relative scores starting at T-1-i.
    size_t start = row * (2 * t - 1) + t - 1 - row % t;
    const float *x = b.scores + row * t;
    const float *y = b.position + start;
    float *out = b.dst + row * t;
    for (size_t j = 0; j < t; ++j) {
      out[j] = x[j] + y[j];
    }
  }
};

template <class Kernel>
class FloatOp : public Ort::CustomOpBase<FloatOp<Kernel>, Kernel, true> {
 public:
  FloatOp(const char *name, size_t inputs) : name_(name), inputs_(inputs) {}

  OrtStatus *CreateKernelV2(const OrtApi &, const OrtKernelInfo *,
                            void **kernel) const {
    *kernel = new Kernel();
    return nullptr;
  }

  const char *GetName() const { return name_; }
  size_t GetInputTypeCount() const { return inputs_; }
  size_t GetOutputTypeCount() const { return 1; }

  ONNXTensorElementDataType GetInputType(size_t) const {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }

  ONNXTensorElementDataType GetOutputType(size_t) const {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }

 private:
  const char *name_;
  size_t inputs_;
};

}  // namespace zipvoice

// The domain and its operators must outlive the decoder session.
class ZipvoiceCpuOps {
 public:
  void Register(Ort::SessionOptions *options) {
    if (zipvoice::HasCpuKernels()) {
      domain_ = Ort::CustomOpDomain("zipvoice");
      domain_.Add(&left_);
      domain_.Add(&right_);
      domain_.Add(&shift_);
#if defined(SHERPA_ONNX_ZIPVOICE_SME)
      if (zipvoice::HasPackedLinear()) {
        domain_.Add(&linear_);
      }
#endif
      options->Add(domain_);
    }
  }

 private:
  zipvoice::FloatOp<zipvoice::SwooshKernel<true>> left_{"SwooshL", 1};
  zipvoice::FloatOp<zipvoice::SwooshKernel<false>> right_{"SwooshR", 1};
  zipvoice::FloatOp<zipvoice::RelativeShiftAddKernel> shift_{"RelativeShiftAdd",
                                                             2};
#if defined(SHERPA_ONNX_ZIPVOICE_SME)
  zipvoice::PackedLinearOp linear_;
#endif
  Ort::CustomOpDomain domain_{nullptr};
};

}  // namespace sherpa_onnx
#else
namespace sherpa_onnx {
// ONNX Runtime inlines the functions embedded in the model on other targets.
class ZipvoiceCpuOps {
 public:
  void Register(Ort::SessionOptions *) {}
};
}  // namespace sherpa_onnx
#endif

#endif  // SHERPA_ONNX_CSRC_ZIPVOICE_CPU_OPS_H_
