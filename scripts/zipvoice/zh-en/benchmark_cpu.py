#!/usr/bin/env python3
"""Compare warm ZipVoice CPU latency with the same prompt, text and step count."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import sherpa_onnx
import soundfile as sf


def create_tts(decoder, num_threads, provider="cpu"):
    model = sherpa_onnx.OfflineTtsZipvoiceModelConfig(
        encoder="./sherpa-onnx-zipvoice-distill-int8-zh-en-emilia/encoder.int8.onnx",
        decoder=decoder,
        lexicon="./sherpa-onnx-zipvoice-distill-int8-zh-en-emilia/lexicon.txt",
        tokens="./sherpa-onnx-zipvoice-distill-int8-zh-en-emilia/tokens.txt",
        vocoder="./vocos_24khz.onnx",
    )
    config = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            zipvoice=model, num_threads=num_threads, provider=provider
        )
    )
    if not config.validate():
        raise ValueError("Check the ZipVoice and Vocos model paths")
    return sherpa_onnx.OfflineTts(config)


def measure(tts, config, text, runs):
    """Exclude one warm-up and measure each RTF against its own output duration."""
    tts.generate(text, config)
    times = []
    durations = []
    for _ in range(runs):
        start = perf_counter()
        audio = tts.generate(text, config)
        times.append(perf_counter() - start)
        samples = np.asarray(audio.samples)
        if not np.isfinite(samples).all() or not samples.any():
            raise RuntimeError("Invalid or silent audio")
        durations.append(samples.size / audio.sample_rate)

    rtfs = [t / d for t, d in zip(times, durations)]
    print(
        f"{runs} runs, median latency {median(times):.3f} s, "
        f"median RTF {median(rtfs):.3f}, aggregate RTF {sum(times) / sum(durations):.3f}, "
        f"range {min(rtfs):.3f}–{max(rtfs):.3f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--num-threads",
        type=int,
        default=4,
        help="CPU threads per session (default: 4)",
    )
    parser.add_argument(
        "--sme", action="store_true", help="Also benchmark decoder.sme.onnx on macOS"
    )
    args = parser.parse_args()
    if args.num_threads < 1:
        parser.error("--num-threads must be positive")

    prompt, rate = sf.read(
        "./sherpa-onnx-zipvoice-distill-int8-zh-en-emilia/test_wavs/news-female.wav",
        dtype="float32",
    )
    config = sherpa_onnx.GenerationConfig()
    # The first greeting ends in a pause at 2.85 seconds.
    config.reference_audio = prompt[: int(2.85 * rate)]
    config.reference_sample_rate = rate
    config.reference_text = "各位村民, 大家新年好!"
    config.num_steps = 4
    text = "今天天气很好，我们一起去公园散步吧。"
    print(
        f"sherpa-onnx {sherpa_onnx.version}, ORT {sherpa_onnx.onnxruntime_version}, "
        f"{args.num_threads} threads"
    )
    original = create_tts(
        "./sherpa-onnx-zipvoice-distill-int8-zh-en-emilia/decoder.int8.onnx",
        args.num_threads,
    )
    print("Original decoder, default splitting")
    measure(original, config, text, 5)
    # Avoid repeating the prompt for the two clauses of this sentence.
    config.extra = {"min_words_in_sentence": "20"}
    print("Original decoder, merged")
    measure(original, config, text, 5)
    del original
    provider = f"cpu:{Path(__file__).with_name('zipvoice-cpu.conf')}"
    optimized = create_tts(
        "./sherpa-onnx-zipvoice-distill-int8-zh-en-emilia/decoder.cpu.onnx",
        args.num_threads,
        provider=provider,
    )
    print("Optimized decoder, merged, 200 us spin limit")
    measure(optimized, config, text, 10)

    if args.sme:
        del optimized
        packed = create_tts(
            "./sherpa-onnx-zipvoice-distill-int8-zh-en-emilia/decoder.sme.onnx",
            args.num_threads,
            provider=provider,
        )
        print("Packed decoder, merged, 200 us spin limit")
        measure(packed, config, text, 10)


if __name__ == "__main__":
    main()
