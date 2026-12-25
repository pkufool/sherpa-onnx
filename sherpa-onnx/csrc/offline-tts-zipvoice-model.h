// sherpa-onnx/csrc/offline-tts-zipvoice-model.h
//
// Copyright (c)  2025  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_OFFLINE_TTS_ZIPVOICE_MODEL_H_
#define SHERPA_ONNX_CSRC_OFFLINE_TTS_ZIPVOICE_MODEL_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "onnxruntime_cxx_api.h"  // NOLINT
#include "sherpa-onnx/csrc/offline-tts-model-config.h"
#include "sherpa-onnx/csrc/offline-tts-zipvoice-model-meta-data.h"

namespace sherpa_onnx {

struct ZipvoiceEditLayout;

// Called after each flow-matching step with the number of finished steps
// (1..num_steps). Return false to stop; Run() then returns an empty value.
using ZipvoiceStepCallback = std::function<bool(
    int32_t /*finished_steps*/, int32_t /*num_steps*/)>;

class OfflineTtsZipvoiceModel {
 public:
  ~OfflineTtsZipvoiceModel();

  explicit OfflineTtsZipvoiceModel(const OfflineTtsModelConfig &config);

  template <typename Manager>
  OfflineTtsZipvoiceModel(Manager *mgr, const OfflineTtsModelConfig &config);

  /// Return float32 mel frames of shape (1, num_frames, mel_dim).
  /// For continuation, return only generated frames. For an edit, pass the
  /// first nonempty region as prompt_tokens, the remaining text as tokens,
  /// and the full speech condition with a zero gap as prompt_features. Return
  /// the full mel with real context, repeating the final frame for the
  /// vocoder when there is no right prompt. The layout is borrowed
  /// only for this call. Cancellation or an invalid layout returns null.
  Ort::Value Run(Ort::Value tokens, Ort::Value prompt_tokens,
                 Ort::Value prompt_features, float speed, int32_t num_steps,
                 float t_shift = 0.5f, float guidance_scale = 1.0f,
                 const ZipvoiceStepCallback &on_step = nullptr,
                 const ZipvoiceEditLayout *edit = nullptr) const;

  const OfflineTtsZipvoiceModelMetaData &GetMetaData() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_TTS_ZIPVOICE_MODEL_H_
