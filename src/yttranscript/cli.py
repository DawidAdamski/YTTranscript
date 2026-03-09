from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from faster_whisper import WhisperModel


@dataclass
class SegmentRecord:
    start: float
    end: float
    text: str


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Transcribe a Polish video or audio file with Whisper."
    )
    parser.add_argument("input", type=Path, help="Path to a video or audio file.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Path for the plain text transcript. Defaults next to the source file.",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        type=Path,
        help="Optional path for structured JSON output.",
    )
    parser.add_argument(
        "--srt",
        action="store_true",
        help="Also write subtitles in SRT format next to the transcript.",
    )
    parser.add_argument(
        "--model",
        default="large-v3",
        help="Whisper model name. Examples: small, medium, large-v3.",
    )
    parser.add_argument(
        "--language",
        default="pl",
        help="Language code to force during transcription. Defaults to pl.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Inference device. Defaults to auto: try cuda first, then fall back to cpu.",
    )
    parser.add_argument(
        "--compute-type",
        default="auto",
        help="Backend precision. Defaults to auto.",
    )
    parser.add_argument(
        "--beam-size",
        default=5,
        type=int,
        help="Beam size for decoding. Higher can improve accuracy but is slower.",
    )
    return parser


def choose_output_path(input_path: Path, requested_output: Path | None) -> Path:
    if requested_output is not None:
        return requested_output
    return input_path.with_suffix(".txt")


def select_compute_type(device: str, requested: str) -> str:
    if requested != "auto":
        return requested
    if device == "cuda":
        return "float16"
    return "int8"


def load_model(model_name: str, device: str, compute_type: str) -> WhisperModel:
    return WhisperModel(model_name, device=device, compute_type=compute_type)


def load_model_with_fallback(
    model_name: str,
    requested_device: str,
    requested_compute_type: str,
) -> tuple[WhisperModel, str, str]:
    devices = ["cuda", "cpu"] if requested_device == "auto" else [requested_device]
    last_error: Exception | None = None

    for device in devices:
        compute_type = select_compute_type(device, requested_compute_type)
        try:
            model = load_model(model_name, device, compute_type)
            if requested_device == "auto" and device == "cpu" and last_error is not None:
                print(
                    "CUDA unavailable, falling back to CPU inference.",
                    file=sys.stderr,
                )
            return model, device, compute_type
        except Exception as error:
            last_error = error
            if requested_device != "auto":
                raise

    assert last_error is not None
    raise last_error


def normalize_segments(segments: Iterable) -> list[SegmentRecord]:
    return [
        SegmentRecord(
            start=segment.start,
            end=segment.end,
            text=segment.text.strip(),
        )
        for segment in segments
    ]


def write_text_output(path: Path, segments: list[SegmentRecord]) -> None:
    text = "\n".join(segment.text for segment in segments if segment.text)
    path.write_text(text + ("\n" if text else ""), encoding="utf-8")


def write_json_output(path: Path, segments: list[SegmentRecord], info: object) -> None:
    payload = {
        "language": getattr(info, "language", None),
        "duration": getattr(info, "duration", None),
        "segments": [asdict(segment) for segment in segments],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def format_srt_timestamp(seconds: float) -> str:
    total_ms = max(0, round(seconds * 1000))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, milliseconds = divmod(remainder, 1_000)
    return f"{hours:02}:{minutes:02}:{secs:02},{milliseconds:03}"


def write_srt_output(path: Path, segments: list[SegmentRecord]) -> None:
    lines: list[str] = []
    for index, segment in enumerate(segments, start=1):
        if not segment.text:
            continue
        lines.extend(
            [
                str(index),
                f"{format_srt_timestamp(segment.start)} --> {format_srt_timestamp(segment.end)}",
                segment.text,
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    input_path = args.input.expanduser().resolve()
    if not input_path.exists():
        parser.error(f"Input file does not exist: {input_path}")

    output_path = choose_output_path(input_path, args.output)
    model, device, compute_type = load_model_with_fallback(
        args.model, args.device, args.compute_type
    )

    segments_iter, info = model.transcribe(
        str(input_path),
        language=args.language,
        beam_size=args.beam_size,
        vad_filter=True,
    )
    segments = normalize_segments(segments_iter)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_text_output(output_path, segments)

    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        write_json_output(args.json_output, segments, info)

    if args.srt:
        srt_path = output_path.with_suffix(".srt")
        write_srt_output(srt_path, segments)

    print(f"Transcript written to: {output_path}")
    if args.json_output:
        print(f"JSON written to: {args.json_output}")
    if args.srt:
        print(f"SRT written to: {output_path.with_suffix('.srt')}")
    print(f"Model: {args.model} | Device: {device} | Compute type: {compute_type}")


if __name__ == "__main__":
    main()
