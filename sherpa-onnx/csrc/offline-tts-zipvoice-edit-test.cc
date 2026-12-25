// sherpa-onnx/csrc/offline-tts-zipvoice-edit-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-tts-zipvoice-edit.h"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"

namespace sherpa_onnx {

TEST(ZipvoiceEdit, AlignRepeatedWordsAndSilence) {
  ZipvoiceEdit edit;
  edit.parts = {"Go, go ", "go home", " now!"};
  ForcedAlignmentResult result;
  result.tiers.push_back({"words",
                          {{0, 1, "go"},
                           {1, 2, "go"},
                           {2, 3, ""},
                           {3, 4, "go"},
                           {4, 5, "home"},
                           {5, 6, "now"}}});
  double start = 0;
  double stop = 0;
  ASSERT_TRUE(edit.FindTimes(result, &start, &stop));
  EXPECT_EQ(start, 3);
  EXPECT_EQ(stop, 5);

  edit.parts = {"go go g", "o home", " now"};
  EXPECT_FALSE(edit.FindTimes(result, &start, &stop));
  edit.parts = {"go go ", "go back", " now"};
  EXPECT_FALSE(edit.FindTimes(result, &start, &stop));

  edit.parts = {"我爱", "北京", "。你呢？"};
  result.tiers[0].intervals = {{0, 1, "我"}, {1, 2, "爱"}, {2, 3, "北"},
                               {3, 4, "京"}, {4, 5, "你"}, {5, 6, "呢"}};
  ASSERT_TRUE(edit.FindTimes(result, &start, &stop));
  EXPECT_EQ(start, 2);
  EXPECT_EQ(stop, 4);

  edit.parts = {"", "我爱", "北京。你呢？"};
  ASSERT_TRUE(edit.FindTimes(result, &start, &stop));
  EXPECT_EQ(start, 0);
  EXPECT_EQ(stop, 2);
  edit.parts = {"我爱北京。", "你呢", "？"};
  ASSERT_TRUE(edit.FindTimes(result, &start, &stop));
  EXPECT_EQ(start, 4);
  EXPECT_EQ(stop, 6);
}

TEST(ZipvoiceEdit, SplicePreservesContext) {
  GenerationConfig config;
  config.reference_text = "one {two} three";
  config.reference_sample_rate = 1000;
  config.reference_audio.resize(1000, 0.25f);
  config.extra = {{"edit_start", "0.2"}, {"edit_end", "0.6"}};
  ZipvoiceEdit edit;
  ASSERT_TRUE(edit.Init(config));
  EXPECT_EQ(edit.num_samples, 400);

  config.extra["edit_duration"] = "0.15";
  ASSERT_TRUE(edit.Init(config));
  EXPECT_EQ(edit.parts[0], "one ");
  EXPECT_EQ(edit.parts[2], " three");
  EXPECT_EQ(edit.num_samples, 150);
  EXPECT_TRUE(edit.Splice(config, std::vector<float>(149)).samples.empty());
  auto out = edit.Splice(config, std::vector<float>(152, -0.5f));
  ASSERT_EQ(out.samples.size(), 750);
  EXPECT_EQ(out.sample_rate, 1000);
  EXPECT_TRUE(std::equal(out.samples.begin(), out.samples.begin() + 200,
                         config.reference_audio.begin()));
  EXPECT_TRUE(std::equal(out.samples.begin() + 350, out.samples.end(),
                         config.reference_audio.begin() + 600));
  EXPECT_EQ(out.samples[200], 0.25f);
  EXPECT_EQ(out.samples[275], -0.5f);
  EXPECT_EQ(out.samples[349], 0.25f);
}

TEST(ZipvoiceEdit, FirstAndLastWords) {
  GenerationConfig config;
  config.reference_sample_rate = 1000;
  config.reference_audio.resize(1001, 0.25f);
  config.reference_text = "  {one} two.";
  config.extra = {{"edit_end", "0.4"}};
  ZipvoiceEdit edit;
  ASSERT_TRUE(edit.Init(config));
  EXPECT_TRUE(edit.parts[0].empty());
  EXPECT_EQ(edit.begin, 0);
  EXPECT_EQ(edit.end, 400);
  auto first = edit.Splice(config, std::vector<float>(400, -0.5f));
  ASSERT_EQ(first.samples.size(), 1001);
  EXPECT_EQ(first.samples.front(), 0);
  EXPECT_EQ(first.samples[200], -0.5f);
  EXPECT_TRUE(std::equal(first.samples.begin() + 400, first.samples.end(),
                         config.reference_audio.begin() + 400));
  config.extra["edit_start"] = "0";
  ASSERT_TRUE(edit.Init(config));

  config.reference_text = "one {two}.";
  config.extra = {{"edit_start", "0.4"}, {"edit_duration", "0.3"}};
  ASSERT_TRUE(edit.Init(config));
  EXPECT_TRUE(edit.parts[2].empty());
  EXPECT_EQ(edit.begin, 400);
  EXPECT_EQ(edit.end, 1001);
  auto last = edit.Splice(config, std::vector<float>(300, -0.5f));
  ASSERT_EQ(last.samples.size(), 700);
  EXPECT_TRUE(std::equal(last.samples.begin(), last.samples.begin() + 400,
                         config.reference_audio.begin()));
  EXPECT_EQ(last.samples[500], -0.5f);
  EXPECT_EQ(last.samples.back(), 0);
  config.extra["edit_end"] = "1.001";
  ASSERT_TRUE(edit.Init(config));
  config.extra["edit_end"] = "1.002";
  EXPECT_FALSE(edit.Init(config));
}

TEST(ZipvoiceEdit, BracesRequestEditingWithoutOptions) {
  GenerationConfig config;
  config.reference_text = "one two three";
  EXPECT_FALSE(ZipvoiceEdit::Requested(config));
  for (auto text :
       {"{one} two", "one {two} three", "one {two}.", "one {two", "one two}"}) {
    config.reference_text = text;
    EXPECT_TRUE(ZipvoiceEdit::Requested(config));
  }
  config.reference_text = "one two";
  config.extra["edit_duration"] = "0.5";
  EXPECT_TRUE(ZipvoiceEdit::Requested(config));
}

TEST(ZipvoiceEdit, RejectInvalidRequests) {
  GenerationConfig config;
  config.reference_sample_rate = 1000;
  config.reference_audio.resize(1000);
  config.reference_text = "one {two} three";
  ZipvoiceEdit edit;
  config.extra["edit_start"] = "0.4";
  EXPECT_TRUE(ZipvoiceEdit::Requested(config));
  EXPECT_FALSE(edit.Init(config));
  for (auto end : {"nan", "inf", "0.3", "0.4", "1", "0.6s"}) {
    config.extra["edit_end"] = end;
    EXPECT_FALSE(edit.Init(config));
  }
  config.extra["edit_end"] = "0.6";
  config.extra["edit_mfa_model_dir"] = "unused";
  EXPECT_FALSE(edit.Init(config));
  config.extra.erase("edit_mfa_model_dir");
  for (auto text : {"a b", "{a b}", " {a b}.", "a {} b", "a {b} {c} d"}) {
    config.reference_text = text;
    EXPECT_FALSE(edit.Init(config));
  }
}

TEST(ZipvoiceEdit, TokenBoundaries) {
  ZipvoiceEditLayout layout;
  layout.tokens = {2, 1, 2};
  layout.frames = {3, 4, 5};
  EXPECT_EQ(layout.TokenIndices(),
            (std::vector<int64_t>{0, 0, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4}));
  layout.frames[2] = 1;
  EXPECT_TRUE(layout.TokenIndices().empty());
  layout.tokens = {0, 2, 1};
  layout.frames = {0, 3, 2};
  EXPECT_EQ(layout.TokenIndices(), (std::vector<int64_t>{0, 0, 1, 2, 2}));
  layout.tokens = {1, 2, 0};
  layout.frames = {2, 3, 0};
  EXPECT_EQ(layout.TokenIndices(), (std::vector<int64_t>{0, 0, 1, 1, 2}));
  layout.frames[2] = 1;
  EXPECT_TRUE(layout.TokenIndices().empty());
  layout.tokens = {0, 2, 0};
  layout.frames = {0, 3, 0};
  EXPECT_TRUE(layout.TokenIndices().empty());
}

}  // namespace sherpa_onnx
