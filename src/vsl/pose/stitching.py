"""Pose sequence loading, hold frames, linear transition smoothing, and normalization."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from pose_format import Pose
from pose_format.utils.generic import normalize_pose_size, pose_normalization_info


def smooth_transition(frame_a: np.ndarray, frame_b: np.ndarray, steps: int = 6) -> np.ndarray:
    """Linearly interpolate intermediate pose frames between `frame_a` and `frame_b`."""
    if steps <= 0:
        return np.empty((0, *frame_a.shape), dtype=frame_a.dtype)
    frames = []
    for i in range(1, steps + 1):
        alpha = i / (steps + 1)
        frames.append((1.0 - alpha) * frame_a + alpha * frame_b)
    return np.stack(frames, axis=0)


def hold_last_frame(
    data: np.ndarray, conf: np.ndarray, hold: int = 5
) -> Tuple[np.ndarray, np.ndarray]:
    """Repeat the final frame of a sign clip to introduce a natural pause."""
    if hold <= 0:
        return (
            np.empty((0, *data.shape[1:]), dtype=data.dtype),
            np.empty((0, *conf.shape[1:]), dtype=conf.dtype),
        )
    hold_data = np.repeat(data[-1:], hold, axis=0)
    hold_conf = np.repeat(conf[-1:], hold, axis=0)
    return hold_data, hold_conf


def merge_pose_files(
    video_ids: List[str],
    pose_dir: str | Path,
    output_path: Optional[str | Path] = None,
    hold_frames: int = 5,
    transition_steps: int = 6,
    normalize: bool = True,
) -> Optional[Pose]:
    """Load `.pose` files for `video_ids`, stitch with smooth transitions, and optionally normalize."""
    pose_root = Path(pose_dir)
    poses: List[Pose] = []
    missing: List[str] = []

    for vid in video_ids:
        pose_file = pose_root / f"{vid}.pose"
        if not pose_file.is_file():
            missing.append(pose_file.name)
            continue
        with pose_file.open("rb") as f:
            poses.append(Pose.read(f.read()))

    if missing:
        print(f"[WARN] Missing {len(missing)} pose file(s) in {pose_root}: {missing[:10]}")

    if not poses:
        return None

    all_data = []
    all_conf = []
    base_pose = poses[0]

    for idx, pose in enumerate(poses):
        data = np.asarray(pose.body.data)
        conf = np.asarray(pose.body.confidence)

        all_data.append(data)
        all_conf.append(conf)

        if hold_frames > 0:
            h_data, h_conf = hold_last_frame(data, conf, hold=hold_frames)
            all_data.append(h_data)
            all_conf.append(h_conf)

        if idx < len(poses) - 1 and transition_steps > 0:
            next_first = np.asarray(poses[idx + 1].body.data)[0]
            s_data = smooth_transition(data[-1], next_first, steps=transition_steps)
            s_conf = np.ones((transition_steps, *conf.shape[1:]), dtype=conf.dtype)
            all_data.append(s_data)
            all_conf.append(s_conf)

    merged_data = np.concatenate(all_data, axis=0)
    merged_conf = np.concatenate(all_conf, axis=0)

    merged_pose = Pose(base_pose.header, base_pose.body)
    mask = np.broadcast_to((merged_conf == 0)[..., None], merged_data.shape).copy()
    merged_pose.body.data = np.ma.masked_array(merged_data, mask=mask)
    merged_pose.body.confidence = merged_conf

    if normalize:
        merged_pose = merged_pose.normalize(pose_normalization_info(merged_pose.header))
        normalize_pose_size(merged_pose)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("wb") as f:
            merged_pose.write(f)

    return merged_pose
