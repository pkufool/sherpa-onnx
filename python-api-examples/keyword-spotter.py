#!/usr/bin/env python3

"""
This file demonstrates how to use sherpa-onnx Python API to do keyword spotting
from wave file(s).

Please refer to
https://k2-fsa.github.io/sherpa/onnx/kws/pretrained_models/index.html
to download pre-trained models.

(1) Pass audio files directly on the command line:

    ./python-api-examples/keyword-spotter.py \
      --tokens=/path/to/tokens.txt \
      --encoder=/path/to/encoder.onnx \
      --decoder=/path/to/decoder.onnx \
      --joiner=/path/to/joiner.onnx \
      --keywords-file=/path/to/test_keywords.txt \
      /path/to/0.wav \
      /path/to/1.wav

(2) Pass a text file listing the audio files, one path per line:

    ./python-api-examples/keyword-spotter.py \
      --tokens=/path/to/tokens.txt \
      --encoder=/path/to/encoder.onnx \
      --decoder=/path/to/decoder.onnx \
      --joiner=/path/to/joiner.onnx \
      --keywords-file=/path/to/test_keywords.txt \
      --audio-list=/path/to/wave_list.txt \
      --output=/path/to/result.json

Empty lines and lines starting with "#" in the audio list are ignored.

The results are emitted as JSON. They are printed to the screen and, if
--output is given, also written to that file.
"""
import argparse
import json
import sys
import wave
from pathlib import Path
from typing import List, Tuple

import numpy as np
import sherpa_onnx


def get_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--tokens",
        type=str,
        required=True,
        help="Path to tokens.txt",
    )

    parser.add_argument(
        "--encoder",
        type=str,
        required=True,
        help="""Path to the encoder model, e.g.,
        encoder-epoch-12-avg-2-chunk-16-left-64.onnx""",
    )

    parser.add_argument(
        "--decoder",
        type=str,
        required=True,
        help="""Path to the decoder model, e.g.,
        decoder-epoch-12-avg-2-chunk-16-left-64.onnx""",
    )

    parser.add_argument(
        "--joiner",
        type=str,
        required=True,
        help="""Path to the joiner model, e.g.,
        joiner-epoch-12-avg-2-chunk-16-left-64.onnx""",
    )

    parser.add_argument(
        "--keywords-file",
        type=str,
        required=True,
        help="""The file containing keywords, one word/phrase per line, and for
        each phrase the bpe/cjkchar/pinyin are separated by a space.""",
    )

    parser.add_argument(
        "--audio-list",
        type=str,
        default="",
        help="""A text file listing input wave files, one path per line. Empty
        lines and lines starting with "#" are ignored. You can use this together
        with, or instead of, the positional sound files.""",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="""If given, the results are written to this file. The results are
        always printed to the screen.""",
    )

    parser.add_argument(
        "--num-threads",
        type=int,
        default=2,
        help="Number of threads for neural network computation",
    )

    parser.add_argument(
        "--keywords-score",
        type=float,
        default=1.0,
        help="""The boosting score of each token for keywords. The larger the
        easier to survive beam search.""",
    )

    parser.add_argument(
        "--keywords-threshold",
        type=float,
        default=0.25,
        help="""The trigger threshold (i.e., probability) of the keyword. The
        larger the harder to trigger.""",
    )

    parser.add_argument(
        "--num-trailing-blanks",
        type=int,
        default=1,
        help="""The number of trailing blanks a keyword should be followed.
        Set to a larger value (e.g., 8) when your keywords have overlapping
        tokens between each other.""",
    )

    parser.add_argument(
        "sound_files",
        type=str,
        nargs="*",
        default=[],
        help="The input sound file(s) to process. Each file must be of WAVE "
        "format with a single channel, and each sample has 16-bit, "
        "i.e., int16_t. The sample rate of the file can be arbitrary.",
    )

    return parser.parse_args()


def assert_file_exists(filename: str):
    assert Path(filename).is_file(), (
        f"{filename} does not exist!\n"
        "Please refer to "
        "https://k2-fsa.github.io/sherpa/onnx/kws/pretrained_models/index.html "
        "to download it"
    )


def read_wave(wave_filename: str) -> Tuple[np.ndarray, int]:
    """
    Args:
      wave_filename:
        Path to a wave file. It should be single channel and each sample should
        be 16-bit. Its sample rate does not need to be 16kHz.
    Returns:
      Return a tuple containing:
       - A 1-D array of dtype np.float32 containing the samples, which are
       normalized to the range [-1, 1].
       - sample rate of the wave file
    """

    with wave.open(wave_filename) as f:
        assert f.getnchannels() == 1, f.getnchannels()
        assert f.getsampwidth() == 2, f.getsampwidth()  # it is in bytes
        num_samples = f.getnframes()
        samples = f.readframes(num_samples)
        samples_int16 = np.frombuffer(samples, dtype=np.int16)
        samples_float32 = samples_int16.astype(np.float32)

        samples_float32 = samples_float32 / 32768
        return samples_float32, f.getframerate()


def read_audio_list(list_filename: str) -> List[str]:
    """Read a list of wave files from a text file.

    Each non-empty line that does not start with "#" is treated as a path.
    Relative paths are resolved against the directory containing the list file.

    Args:
      list_filename:
        Path to the text file listing wave files.
    Returns:
      A list of wave file paths.
    """
    base_dir = Path(list_filename).resolve().parent
    files: List[str] = []
    with open(list_filename, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            path = Path(line)
            if not path.is_absolute():
                path = base_dir / path
            files.append(str(path))
    return files


def create_keyword_spotter(args: argparse.Namespace) -> sherpa_onnx.KeywordSpotter:
    return sherpa_onnx.KeywordSpotter(
        tokens=args.tokens,
        encoder=args.encoder,
        decoder=args.decoder,
        joiner=args.joiner,
        keywords_file=args.keywords_file,
        num_threads=args.num_threads,
        keywords_score=args.keywords_score,
        keywords_threshold=args.keywords_threshold,
        num_trailing_blanks=args.num_trailing_blanks,
    )


def process_file(
    kws: sherpa_onnx.KeywordSpotter, wave_filename: str
) -> List[dict]:
    """Run keyword spotting on a single wave file.

    Returns:
      A list of detections. Each detection is a dict with keys:
      keyword, start, end, tokens. start/end are in seconds.
    """
    samples, sample_rate = read_wave(wave_filename)
    tail_paddings = np.zeros(int(0.66 * sample_rate), dtype=np.float32)

    s = kws.create_stream()
    s.accept_waveform(sample_rate, samples)
    s.accept_waveform(sample_rate, tail_paddings)
    s.input_finished()

    detections: List[dict] = []
    while kws.is_ready(s):
        kws.decode_stream(s)
        r = kws.get_result(s)
        if r != "":
            # Remember to call reset right after detecting a keyword
            timestamps = kws.timestamps(s)
            tokens = kws.tokens(s)
            kws.reset_stream(s)

            detections.append(
                {
                    "keyword": r,
                    "start": round(timestamps[0], 3) if timestamps else 0.0,
                    "end": round(timestamps[-1], 3) if timestamps else 0.0,
                    "tokens": tokens,
                }
            )
    return detections


def main():
    args = get_args()

    assert_file_exists(args.tokens)
    assert_file_exists(args.encoder)
    assert_file_exists(args.decoder)
    assert_file_exists(args.joiner)
    assert_file_exists(args.keywords_file)
    assert args.num_threads > 0, args.num_threads

    # Collect wave files from both the audio list and the positional arguments.
    wave_files: List[str] = []
    if args.audio_list:
        assert_file_exists(args.audio_list)
        wave_files.extend(read_audio_list(args.audio_list))
    wave_files.extend(args.sound_files)

    if not wave_files:
        print("Please specify at least one input wave file.")
        print("Use positional sound files and/or --audio-list.")
        return

    for wave_filename in wave_files:
        assert_file_exists(wave_filename)

    kws = create_keyword_spotter(args)

    results: List[dict] = []
    for wave_filename in wave_files:
        detections = process_file(kws, wave_filename)
        results.append({"file": wave_filename, "keywords": detections})

    output = json.dumps(results, ensure_ascii=False, indent=2)

    print(output)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(output + "\n")
        print(f"Results saved to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
