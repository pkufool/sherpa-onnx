// sherpa-onnx/csrc/offline-tts-zipvoice-edit.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-tts-zipvoice-edit.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <limits>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

static std::u32string WordKey(const std::string &text) {
  std::u32string key;
  for (char32_t c : Utf8ToUtf32(text)) {
    if (IsLexiconWordChar(c)) {
      key.push_back(ToSimpleLower(c));
    }
  }
  return key;
}

bool ZipvoiceEdit::Requested(const GenerationConfig &config) {
  return config.reference_text.find_first_of("{}") != std::string::npos ||
         config.extra.count("edit_start") || config.extra.count("edit_end") ||
         config.extra.count("edit_duration") ||
         config.extra.count("edit_mfa_model_dir");
}

static std::string FindMfaModelDir(const std::string &text,
                                   const std::string &encoder) {
  const char *env = std::getenv("ZIPVOICE_MFA_MODEL_DIR");
  if (env && *env) {
    return env;
  }

  // Match the recording's transcript, independent of the replacement.
  std::string name =
      ContainsCJK(WordKey(text)) ? "zh-aishell3-pinyin" : "english-mfa-v3.1.0";
  auto sep = encoder.find_last_of("/\\");
  auto dir = sep == std::string::npos ? "./" : encoder.substr(0, sep + 1);

  // Check beside the supplied directory before ".." follows a symlink
  // to the model's physical parent.
  auto parent = dir + "../";
  if (sep != std::string::npos && sep > 0) {
    auto prev = encoder.find_last_of("/\\", sep - 1);
    parent = prev == std::string::npos ? "./" : encoder.substr(0, prev + 1);
  }
  for (const auto &root : {dir, parent, dir + "../", std::string()}) {
    auto path = root + name;
    if (FileExists(path + "/meta.json") && FileExists(path + "/lexicon.txt")) {
      return path;
    }
  }

  SHERPA_ONNX_LOGE(
      "Automatic ZipVoice editing requires '%s'. Extract the MFA model in "
      "the working directory or set ZIPVOICE_MFA_MODEL_DIR to its path.",
      name.c_str());
  return {};
}

bool ZipvoiceEdit::FindTimes(const ForcedAlignmentResult &result, double *start,
                             double *stop) const {
  const auto left = WordKey(parts[0]);
  const auto old = WordKey(parts[1]);
  const auto right = WordKey(parts[2]);
  if (old.empty() || (left.empty() && right.empty())) {
    return false;
  }

  const auto transcript = left + old + right;
  for (const auto &tier : result.tiers) {
    if (tier.name != "words") {
      continue;
    }

    std::u32string aligned;
    double first = -1;
    double last = -1;
    for (const auto &word : tier.intervals) {
      auto key = WordKey(word.text);
      if (key.empty()) {
        continue;
      }
      if (aligned.size() == left.size()) {
        first = word.start;
      }
      aligned += key;
      if (aligned.size() == left.size() + old.size()) {
        last = word.end;
      }
    }
    if (first >= 0 && last > first && aligned == transcript) {
      *start = first;
      *stop = last;
      return true;
    }
  }
  return false;
}

bool ZipvoiceEdit::Init(const GenerationConfig &config,
                        const std::string &encoder /*= ""*/) {
  const auto &text = config.reference_text;
  auto open = text.find_first_of("{}");
  auto close = text.find_last_of("{}");
  if (open == std::string::npos || text[open] != '{' || text[close] != '}' ||
      text.find_first_of("{}", open + 1) != close) {
    SHERPA_ONNX_LOGE("Mark one span in reference_text with {braces}");
    return false;
  }
  parts = {text.substr(0, open), text.substr(open + 1, close - open - 1),
           text.substr(close + 1)};
  // Keep punctuation for MFA without treating it as a separate prompt.
  if (WordKey(parts[0]).empty()) {
    parts[1] = parts[0] + parts[1];
    parts[0].clear();
  }
  if (WordKey(parts[2]).empty()) {
    parts[1] += parts[2];
    parts[2].clear();
  }
  if (WordKey(parts[1]).empty() || (parts[0].empty() && parts[2].empty())) {
    SHERPA_ONNX_LOGE("Expected marked words and context before or after them");
    return false;
  }

  int32_t rate = config.reference_sample_rate;
  const auto &audio = config.reference_audio;
  constexpr int32_t kMaxSamples = std::numeric_limits<int32_t>::max();
  if (rate <= 0 || audio.empty() || audio.size() > kMaxSamples) {
    SHERPA_ONNX_LOGE("Invalid reference audio for ZipVoice editing");
    return false;
  }

  double start = config.GetExtraFloat("edit_start", -1);
  double stop = config.GetExtraFloat("edit_end", -1);
  double duration = static_cast<double>(audio.size()) / rate;
  if (!config.extra.count("edit_start") && !config.extra.count("edit_end")) {
    // GenerationConfig paths are external files. For bundled models use
    // ForcedAligner(mgr, ...) separately and pass the resulting times.
    ForcedAlignerConfig fa;
    if (config.extra.count("edit_mfa_model_dir")) {
      fa.model_dir = config.GetExtraString("edit_mfa_model_dir");
    } else {
      fa.model_dir = FindMfaModelDir(text, encoder);
      if (fa.model_dir.empty()) {
        return false;
      }
    }
    fa.lexicon = fa.model_dir + "/lexicon.txt";
    if (!fa.Validate()) {
      return false;
    }

    try {
      ForcedAligner aligner(fa);
      auto stream = aligner.CreateStream();
      stream->AcceptWaveform(rate, audio.data(), audio.size());
      auto result =
          aligner.Compute(stream.get(), parts[0] + parts[1] + parts[2]);
      if (!FindTimes(result, &start, &stop)) {
        SHERPA_ONNX_LOGE("MFA could not match the marked words");
        return false;
      }
      // MFA rounds to frame boundaries, including the final word.
      if (parts[2].empty() && stop > duration && stop <= duration + 0.01) {
        stop = duration;
      }
    } catch (const std::exception &e) {
      SHERPA_ONNX_LOGE("ZipVoice alignment failed: %s", e.what());
      return false;
    }
  } else {
    if (config.extra.count("edit_mfa_model_dir")) {
      SHERPA_ONNX_LOGE("Use either edit_mfa_model_dir or manual edit times");
      return false;
    }
    if (parts[0].empty() && !config.extra.count("edit_start")) {
      start = 0;
    }
    if (parts[2].empty() && !config.extra.count("edit_end")) {
      stop = duration;
    }
  }

  // Allow a float-valued end time to round to the last sample boundary.
  if (!(start >= 0 && stop > start && stop * rate < audio.size() + 0.5)) {
    SHERPA_ONNX_LOGE(
        "Expected 0 <= edit_start < edit_end <= reference duration");
    return false;
  }
  begin = std::lround(start * rate);
  end = std::lround(stop * rate);
  if (begin >= end || (begin == 0 && !parts[0].empty()) ||
      (end == audio.size() && !parts[2].empty())) {
    SHERPA_ONNX_LOGE("Each marked or context region needs matching audio");
    return false;
  }
  num_samples = end - begin;
  if (config.extra.count("edit_duration")) {
    double n =
        static_cast<double>(config.GetExtraFloat("edit_duration", -1)) * rate;
    if (!(n >= 0.5 && n <= kMaxSamples - (audio.size() - (end - begin)))) {
      SHERPA_ONNX_LOGE("Invalid edit_duration in seconds");
      return false;
    }
    num_samples = std::lround(n);
  }

  return true;
}

GeneratedAudio ZipvoiceEdit::Splice(const GenerationConfig &config,
                                    std::vector<float> patch) const {
  if (patch.size() < num_samples ||
      !std::all_of(patch.begin(), patch.end(),
                   [](float x) { return std::isfinite(x); })) {
    SHERPA_ONNX_LOGE("Invalid or insufficient audio for the requested edit");
    return {};
  }

  const auto &src = config.reference_audio;
  int32_t rate = config.reference_sample_rate;
  int32_t fade = std::min({static_cast<int32_t>(std::lround(rate * 0.005)),
                           (end - begin) / 2, num_samples / 2});
  for (int32_t i = 0; i < fade; ++i) {
    float t = static_cast<float>(i) / std::max(1, fade - 1);
    float first = begin == 0 ? 0.0f : src[begin + i];
    float last = end == src.size() ? 0.0f : src[end - 1 - i];
    patch[i] = (1 - t) * first + t * patch[i];
    int32_t j = num_samples - 1 - i;
    patch[j] = (1 - t) * last + t * patch[j];
  }

  GeneratedAudio ans;
  ans.sample_rate = rate;
  ans.samples.reserve(src.size() - (end - begin) + num_samples);
  ans.samples.insert(ans.samples.end(), src.begin(), src.begin() + begin);
  ans.samples.insert(ans.samples.end(), patch.begin(),
                     patch.begin() + num_samples);
  ans.samples.insert(ans.samples.end(), src.begin() + end, src.end());
  return ans;
}

std::vector<int64_t> ZipvoiceEditLayout::TokenIndices() const {
  if (tokens[1] <= 0 || (tokens[0] == 0 && tokens[2] == 0)) {
    return {};
  }
  std::vector<int64_t> ans;
  int64_t offset = 0;
  for (size_t i = 0; i < tokens.size(); ++i) {
    if (tokens[i] == 0 && frames[i] == 0) {
      continue;
    }
    if (tokens[i] <= 0 || tokens[i] > frames[i]) {
      return {};
    }
    for (int64_t j = 0; j < frames[i]; ++j) {
      ans.push_back(offset + j * tokens[i] / frames[i]);
    }
    offset += tokens[i];
  }
  return ans;
}

}  // namespace sherpa_onnx
