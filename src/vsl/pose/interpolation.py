"""Temporal FPS interpolation for `.pose` files."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pose_format import Pose

from vsl.pose.visualizer import render_pose_to_video


def interpolate_pose_fps(
    pose_path: str | Path,
    target_fps: int = 24,
    kind: str = "linear",
    output_video: Optional[str | Path] = None,
    out_w: Optional[int] = 640,
    out_h: Optional[int] = 360,
) -> Pose:
    """Read a `.pose` file, interpolate to `target_fps`, and optionally render MP4."""
    src = Path(pose_path)
    if not src.is_file():
        raise FileNotFoundError(f"Pose file not found: {src}")

    with src.open("rb") as f:
        pose = Pose.read(f.read())

    if hasattr(pose, "interpolate"):
        pose = pose.interpolate(target_fps, kind=kind)
    else:
        pose = pose.interpolate_fps(target_fps, kind=kind)

    if output_video is not None:
        render_pose_to_video(pose, output_video, out_w=out_w, out_h=out_h)

    return pose
