# File description

- [zipvoice-edit.py](./zipvoice-edit.py) replaces one marked phrase in a
  mono recording using speech before it, after it, or both. Braces enable
  automatic MFA timing. Use `--position first` or `--position last` to try
  one-sided edits. The script includes model downloads. Build the Python
  package from this checkout to use the new generation options.

See [Nemotron 3 diarization](../scripts/nemo/nemotron-3-diarization/README.md)
for model preparation and an end-to-end Python example.

All VAD examples below, including VAD+ASR and speaker identification, use an
explicit stream created with `vad.create_stream()`. Feed chunks with
`vad_stream.accept_waveform(input_sample_rate, samples)`, process ready windows
with `vad.is_ready(vad_stream)` / `vad.process(vad_stream)`, and drain completed
segments with `empty`, `front_of`, and `pop`, passing the same VAD stream.
At EOF or Ctrl+C, call `vad.flush(vad_stream)` and drain the final segments.
A separate `input_finished()` call is unnecessary. Speech samples and segment
positions use the configured VAD sample rate (16000 by default).

The simulated streaming Paraformer and SenseVoice examples use
`vad.current_segment_of(vad_stream)` for partial recognition and queued segments
for final recognition. ASR and speaker-embedding streams are separate from the
VAD stream.

- [./http_server.py](./http_server.py) It defines which files to serve.
  Files are saved in [./web](./web).
- [non_streaming_server.py](./non_streaming_server.py) WebSocket server for
  non-streaming models.
- [Orukeet](./orukeet.md) Download and serve the multilingual Orukeet model
  using the existing NeMo transducer runtime. The same server options support
  Parakeet TDT v3.
- [online-nemotron-3-speaker-diarization.py](./online-nemotron-3-speaker-diarization.py)
  It streams 16 kHz mono audio to the Nemotron 3 online speaker diarization API
  and prints the detected speaker turns.
- [vad-remove-non-speech-segments.py](./vad-remove-non-speech-segments.py) It uses
  [silero-vad](https://github.com/snakers4/silero-vad) to remove non-speech
  segments from microphone input and concatenate completed speech segments
  into a single file. It uses `create_stream()`, `is_ready()`/`process()`,
  and the per-stream segment accessors. Each microphone read is fed directly
  to the stream, which handles model window sizes internally. On Ctrl+C,
  it finishes and flushes the stream to include the final speech segment.
- [vad-remove-non-speech-segments-from-file.py](./vad-remove-non-speech-segments-from-file.py)
  It feeds a WAV file to the VAD stream and calls `flush(stream)`
  to finish input, process all ready windows, and finalize the last speech
  segment. The stream resamples input audio internally; the output WAV uses the model's 16 kHz sample rate.
- [vad-with-non-streaming-asr.py](./vad-with-non-streaming-asr.py) It shows
  how to use VAD with a non-streaming ASR model for speech recognition from
  a microphone
- [fire-red-vad-with-sense-voice.py](./fire-red-vad-with-sense-voice.py)
  It uses the FireRedVAD ONNX model with Silero-style speech/silence duration
  smoothing to decode a WAV file with SenseVoice.
- [offline-speech-enhancement-gtcrn.py](./offline-speech-enhancement-gtcrn.py)
  It shows how to use the offline speech denoiser API with GTCRN.

- [offline-speech-enhancement-dpdfnet.py](./offline-speech-enhancement-dpdfnet.py)
  It shows how to use the offline speech denoiser API with DPDFNet.

- [online-speech-enhancement-gtcrn.py](./online-speech-enhancement-gtcrn.py)
  It shows how to use the online speech denoiser API with GTCRN.

- [online-speech-enhancement-dpdfnet.py](./online-speech-enhancement-dpdfnet.py)
  It shows how to use the online speech denoiser API with DPDFNet.
  Use 16 kHz DPDFNet models such as `dpdfnet_baseline.onnx`,
  `dpdfnet2.onnx`, `dpdfnet4.onnx`, or `dpdfnet8.onnx` for downstream ASR and
  `dpdfnet2_8khz.onnx` or `dpdfnet8_8khz.onnx` for 8 kHz enhancement.
  Use `dpdfnet2_48khz_hr.onnx` or `dpdfnet8_48khz_hr.onnx` for 48 kHz output.

- [offline-speech-enhancement-voxlock.py](./offline-speech-enhancement-voxlock.py)
  It shows how to use the offline speech denoiser API with VoxLock.

- [offline-speech-enhancement-voxlock-with-voice-sample.py](./offline-speech-enhancement-voxlock-with-voice-sample.py)
  It shows how to use the offline speech denoiser API with VoxLock and a voice
  sample.

- [online-speech-enhancement-voxlock.py](./online-speech-enhancement-voxlock.py)
  It shows how to use the online speech denoiser API with VoxLock.

- [online-speech-enhancement-voxlock-with-voice-sample.py](./online-speech-enhancement-voxlock-with-voice-sample.py)
  It shows how to use the online speech denoiser API with VoxLock and a voice
  sample.

- [pocket-tts.py](./pocket-tts.py) It shows how to use PocketTTS with the
  `GenerationConfig` API.

- [supertonic-tts.py](./supertonic-tts.py) It shows how to use SupertonicTTS
  with the `GenerationConfig` API.

- [zipvoice-tts.py](./zipvoice-tts.py) It shows how to use ZipVoice for
  zero-shot TTS with the `GenerationConfig` API. See also the
  [CPU benchmark](#zipvoice-on-linux-and-macos).

- [zipvoice-tts-play.py](./zipvoice-tts-play.py) It shows how to use ZipVoice
  for zero-shot TTS and plays the generated audio while it is being synthesized.

### ZipVoice on Linux and macOS

Build the Python package from this checkout to enable the Linux x86-64
AVX2/FMA kernels or the macOS Apple Silicon NEON kernels (ONNX Runtime 1.17+).
From the repository root, download and extract the INT8 model and download
`vocos_24khz.onnx` as shown in [zipvoice-tts.py](./zipvoice-tts.py). Then run

```bash
python3 -m pip install . onnx numpy soundfile
model=sherpa-onnx-zipvoice-distill-int8-zh-en-emilia
python3 scripts/zipvoice/zh-en/optimize_decoder.py \
  "$model/decoder.int8.onnx" "$model/decoder.cpu.onnx"
python3 scripts/zipvoice/zh-en/benchmark_cpu.py
```

The converter checks the released decoder's checksum and writes a separate
model. It groups channel slices into splits and embeds ONNX functions for
runtimes without the fused kernels. The Swoosh approximation can change the
output slightly. The original decoder continues to use the standard operators.

The benchmark defaults to four threads. On Apple Silicon, try the performance
core count as a starting point and compare latency on your workload.

```bash
python3 scripts/zipvoice/zh-en/benchmark_cpu.py \
  --num-threads "$(sysctl -n hw.perflevel0.physicalcpu)"
```

On a Mac with 512-bit Arm SME (tested on an M4 Pro), build with a Clang
toolchain that provides `arm_sme.h`. To compare packed INT8 projections
with the two decoders above, run

```bash
python3 scripts/zipvoice/zh-en/optimize_decoder.py --sme \
  "$model/decoder.int8.onnx" "$model/decoder.sme.onnx"
python3 scripts/zipvoice/zh-en/benchmark_cpu.py --sme \
  --num-threads "$(sysctl -n hw.perflevel0.physicalcpu)"
```

Use `decoder.sme.onnx` to enable packed projections. Without matching CPU or
compiler support the model runs its embedded ONNX functions. The packed path
uses ONNX dynamic quantization, which can give different results from ONNX
Runtime's fused KleidiAI kernels. Compare speech quality on your own prompts.

For either optimized decoder use the chosen thread count,
`provider="cpu:scripts/zipvoice/zh-en/zipvoice-cpu.conf"`, four sampling steps
and `config.extra = {"min_words_in_sentence": "20"}`. The last setting groups
short clauses to avoid processing the reference twice. It can change prosody
and delay the first chunk. The benchmark uses a 2.85-second reference and
reports generation time divided by output duration after warm-up, including Vocos.
