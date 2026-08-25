#!/usr/bin/env python3
"""Extract still images from a video at a fixed time interval."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def timestamp_label(seconds: float) -> str:
    total_seconds = int(seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}h{minutes:02d}m{seconds:02d}s"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Save one JPEG image from a video every N seconds."
    )
    parser.add_argument("video", type=Path, help="Path to the input video file")
    parser.add_argument(
        "--interval", type=float, default=5.0, help="Capture interval in seconds (default: 5)"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="Directory for screenshots"
    )
    parser.add_argument(
        "--quality", type=int, default=95, help="JPEG quality, 0-100 (default: 95)"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.video.is_file():
        print(f"Video not found: {args.video}", file=sys.stderr)
        return 1
    if args.interval <= 0:
        print("--interval must be greater than 0.", file=sys.stderr)
        return 1
    if not 0 <= args.quality <= 100:
        print("--quality must be between 0 and 100.", file=sys.stderr)
        return 1

    try:
        import cv2
    except ImportError:
        print(
            "Missing dependency: opencv-python. Install it with:\n"
            "  python3 -m pip install opencv-python",
            file=sys.stderr,
        )
        return 1

    output_dir = args.output_dir or args.video.with_name(f"{args.video.stem}_screenshots")
    output_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        print(f"Could not open video: {args.video}", file=sys.stderr)
        return 1

    duration_ms = capture.get(cv2.CAP_PROP_FRAME_COUNT) / max(capture.get(cv2.CAP_PROP_FPS), 1) * 1000
    timestamp_ms = 0.0
    saved = 0

    while timestamp_ms < duration_ms:
        capture.set(cv2.CAP_PROP_POS_MSEC, timestamp_ms)
        ok, frame = capture.read()
        if not ok:
            print(f"Warning: unable to read at {timestamp_ms / 1000:.2f}s; stopping.", file=sys.stderr)
            break

        timestamp_seconds = timestamp_ms / 1000
        image_path = output_dir / f"frame_{saved:05d}_{timestamp_label(timestamp_seconds)}.jpg"
        if not cv2.imwrite(str(image_path), frame, [cv2.IMWRITE_JPEG_QUALITY, args.quality]):
            print(f"Could not write image: {image_path}", file=sys.stderr)
            capture.release()
            return 1

        print(f"Saved {image_path}  ({timestamp_seconds:.1f}s)")
        saved += 1
        timestamp_ms += args.interval * 1000

    capture.release()
    print(f"Done: {saved} images saved to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
