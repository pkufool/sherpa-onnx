#!/usr/bin/env python3
#
# Copyright (c)  2026  Xiaomi Corporation

"""Replace a phrase at the beginning, middle or end of a recording.

Use a sherpa-onnx build that includes ZipVoice editing. Download the TTS,
vocoder and alignment models into the current directory and run this script.

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia.tar.bz2
  tar xvf sherpa-onnx-zipvoice-distill-int8-zh-en-emilia.tar.bz2
  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt
  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/vocoder-models/vocos_24khz.onnx
  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/english-mfa-v3.1.0.tar.bz2
  tar xvf english-mfa-v3.1.0.tar.bz2
  python3 ./python-api-examples/zipvoice-edit.py
  python3 ./python-api-examples/zipvoice-edit.py --position first
  python3 ./python-api-examples/zipvoice-edit.py --position last
"""

import argparse

import sherpa_onnx
import soundfile as sf


def main():
    parser = argparse.ArgumentParser(description="Edit one phrase in the MFA test WAV")
    parser.add_argument(
        "--position", choices=["first", "middle", "last"], default="middle"
    )
    parser.add_argument(
        "--manual", action="store_true", help="Use known times instead of MFA"
    )
    args = parser.parse_args()

    model_dir = "./sherpa-onnx-zipvoice-distill-int8-zh-en-emilia"
    model = sherpa_onnx.OfflineTtsZipvoiceModelConfig(
        tokens=f"{model_dir}/tokens.txt",
        encoder=f"{model_dir}/encoder.int8.onnx",
        decoder=f"{model_dir}/decoder.int8.onnx",
        vocoder="./vocos_24khz.onnx",
        lexicon="./lexicon-en-us.txt",
        guidance_scale=3.0,
    )
    tts = sherpa_onnx.OfflineTts(
        sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(zipvoice=model, num_threads=2)
        )
    )

    samples, rate = sf.read("./english-mfa-v3.1.0/en.wav", dtype="float32")
    config = sherpa_onnx.GenerationConfig()
    config.reference_audio = samples
    config.reference_sample_rate = rate
    config.num_steps = 8

    if args.position == "first":
        config.reference_text = (
            "{ask not} what your country can do for you, "
            "ask what you can do for your country."
        )
        times = {"edit_end": "0.63"}  # Start at sample zero.
        replacement = "tell me"
    elif args.position == "last":
        config.reference_text = (
            "ask not what your country can do for you, "
            "ask what you can do for your {country}."
        )
        times = {"edit_start": "3.21"}  # Edit through the final sample.
        replacement = "city"
    else:
        config.reference_text = (
            "ask not what your {country} can do for you, "
            "ask what you can do for your country."
        )
        times = {"edit_start": "0.84", "edit_end": "1.22"}
        replacement = "city"

    # Braces alone trigger MFA. Only supply times for a manual override.
    if args.manual:
        config.extra = times
    audio = tts.generate(replacement, config)
    if audio.sample_rate != rate or not len(audio.samples):
        raise RuntimeError("ZipVoice editing failed")
    if "edit_duration" not in config.extra and len(audio.samples) != len(samples):
        raise RuntimeError(
            "Expected a duration-preserving edit. Check the build version"
        )

    output = (
        "edited.wav" if args.position == "middle" else f"edited-{args.position}.wav"
    )
    sf.write(output, audio.samples, audio.sample_rate, subtype="FLOAT")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
