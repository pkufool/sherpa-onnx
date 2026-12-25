// sherpa-onnx/csrc/offline-tts-zipvoice-edit.h
//
// Copyright (c)  2026  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_OFFLINE_TTS_ZIPVOICE_EDIT_H_
#define SHERPA_ONNX_CSRC_OFFLINE_TTS_ZIPVOICE_EDIT_H_

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/forced-aligner.h"
#include "sherpa-onnx/csrc/offline-tts.h"

namespace sherpa_onnx {

/// One edit of a mono reference recording. All offsets use the source rate.
struct ZipvoiceEdit {
  /// Transcript before the mark, original marked words, and remaining text.
  /// A side with no words is empty. Its punctuation stays with the mark.
  std::array<std::string, 3> parts;

  /// First source sample to replace, inclusive.
  int32_t begin = 0;

  /// First sample of the untouched suffix, exclusive end of the edit.
  int32_t end = 0;

  /// Replacement length in samples, defaulting to end - begin.
  int32_t num_samples = 0;

  /// True for marked transcripts or any edit option, even incomplete requests.
  static bool Requested(const GenerationConfig &config);

  /// Parse the marked transcript. Without manual times, look for MFA models
  /// relative to the ZipVoice encoder file and in the working directory.
  /// Invalid requests return false and must never fall through to continuation.
  bool Init(const GenerationConfig &config, const std::string &encoder = "");

  /// Match complete words against parts, ignoring silence and punctuation.
  /// On success set [start, stop) in seconds on the original recording.
  bool FindTimes(const ForcedAlignmentResult &result, double *start,
                 double *stop) const;

  /// Insert the first num_samples of patch at the source rate. Crossfades
  /// stay inside the edit. An undersized patch returns empty audio.
  GeneratedAudio Splice(const GenerationConfig &config,
                        std::vector<float> patch) const;
};

/// Lengths in transcript order. An absent side has zero tokens and frames.
struct ZipvoiceEditLayout {
  /// Number of left, replacement and right tokens, excluding padding.
  std::array<int64_t, 3> tokens = {};

  /// Mel frames for each corresponding region, including the masked gap.
  std::array<int64_t, 3> frames = {};

  /// Map each frame to its text embedding, restarting at each boundary.
  /// Return an empty vector if any region has fewer frames than tokens.
  std::vector<int64_t> TokenIndices() const;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_TTS_ZIPVOICE_EDIT_H_
