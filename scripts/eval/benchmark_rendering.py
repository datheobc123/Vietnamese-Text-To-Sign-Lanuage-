#!/usr/bin/env python3
"""Benchmark skeleton pose frame rendering latency across target resolutions."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pose_format import Pose

from vsl.config import get_active_pose_dir
from vsl.pose.visualizer import PoseVisualizerCustom


def parse_resolution(res: str) -> tuple[int, int]:
    w_str, h_str = res.lower().split("x")
    return int(w_str), int(h_str)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark pose frame rendering speed")
    parser.add_argument("--pose-dir", type=Path, default=get_active_pose_dir())
    parser.add_argument("--resolutions", nargs="+", default=["640x360", "1280x720"])
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--output-csv", type=Path, default=None)
    args = parser.parse_args()

    pose_files = sorted(args.pose_dir.glob("*.pose"))[: args.limit]
    if not pose_files:
        raise FileNotFoundError(f"No .pose files found in {args.pose_dir}")

    print(f"## Pose Rendering Latency Benchmark (N={len(pose_files)} clips from `{args.pose_dir}`)\n")
    print("| Resolution | Mean Clip Time (s) | Mean FPS | Total Frames |")
    print("| :--- | ---: | ---: | ---: |")

    rows = []
    for res_str in args.resolutions:
        out_w, out_h = parse_resolution(res_str)
        clip_times = []
        total_frames = 0
        for pf in pose_files:
            with pf.open("rb") as f:
                pose = Pose.read(f.read())
            vis = PoseVisualizerCustom(pose, out_w=out_w, out_h=out_h)
            t0 = time.perf_counter()
            n_frames = sum(1 for _ in vis.draw())
            elapsed = time.perf_counter() - t0
            clip_times.append(elapsed)
            total_frames += n_frames

        arr = np.asarray(clip_times, dtype=np.float64)
        mean_fps = total_frames / max(arr.sum(), 1e-9)
        print(f"| {out_w}x{out_h} | {arr.mean():.4f} | {mean_fps:.1f} | {total_frames} |")
        rows.append(
            {
                "resolution": f"{out_w}x{out_h}",
                "n_clips": len(pose_files),
                "total_frames": total_frames,
                "mean_clip_sec": float(arr.mean()),
                "mean_fps": float(mean_fps),
            }
        )

    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.output_csv, index=False)
        print(f"\nSaved rendering benchmark to {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
