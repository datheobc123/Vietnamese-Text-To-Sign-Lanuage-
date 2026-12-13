#!/usr/bin/env python3
"""Interpolate a `.pose` file to a target FPS and render an MP4 video."""

from __future__ import annotations

import argparse
from pathlib import Path

from vsl.config import DATA_DIR, RESULTS_DIR
from vsl.pose.interpolation import interpolate_pose_fps


def main() -> int:
    parser = argparse.ArgumentParser(description="Interpolate .pose FPS and render MP4")
    parser.add_argument(
        "--pose",
        type=Path,
        default=DATA_DIR / "sample_poses" / "chao.pose",
        help="Input .pose file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR / "interpolated.mp4",
        help="Output .mp4 path",
    )
    parser.add_argument("--fps", type=int, default=24, help="Target FPS")
    parser.add_argument("--kind", type=str, default="linear", choices=["linear", "quadratic", "cubic"])
    args = parser.parse_args()

    pose = interpolate_pose_fps(args.pose, target_fps=args.fps, kind=args.kind, output_video=args.output)
    print(f"Interpolated {args.pose.name} to {args.fps} FPS ({len(pose.body.data)} frames) -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
