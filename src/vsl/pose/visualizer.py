"""Skeleton pose visualization and MP4 video rendering utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional, Tuple

import numpy as np
from pose_format import Pose
from pose_format.pose_visualizer import PoseVisualizer


class PoseVisualizerCustom(PoseVisualizer):
    """Aspect-ratio-aware pose visualizer supporting target output resolution `(out_w, out_h)`."""

    def __init__(
        self,
        pose: Pose,
        out_w: Optional[int] = 640,
        out_h: Optional[int] = 360,
        thickness: Optional[int] = None,
        preserve_aspect_ratio: bool = True,
    ) -> None:
        super().__init__(pose, thickness=thickness)
        self.orig_w = float(self.pose.header.dimensions.width)
        self.orig_h = float(self.pose.header.dimensions.height)

        self.out_w = int(out_w) if out_w else int(round(self.orig_w))
        self.out_h = int(out_h) if out_h else int(round(self.orig_h))

        raw_data = np.asarray(self.pose.body.data.data, dtype=np.float32)

        if self.orig_w > 0 and self.orig_h > 0:
            if preserve_aspect_ratio:
                scale = min(self.out_w / self.orig_w, self.out_h / self.orig_h)
                scale_x = scale
                scale_y = scale
                offset_x = (self.out_w - self.orig_w * scale) / 2.0
                offset_y = (self.out_h - self.orig_h * scale) / 2.0
            else:
                scale_x = self.out_w / self.orig_w
                scale_y = self.out_h / self.orig_h
                offset_x = 0.0
                offset_y = 0.0
        else:
            scale_x, scale_y, offset_x, offset_y = 1.0, 1.0, 0.0, 0.0

        scaled = raw_data.copy()
        scaled[..., 0] = scaled[..., 0] * scale_x + offset_x
        scaled[..., 1] = scaled[..., 1] * scale_y + offset_y
        self.scaled_data_int = np.around(scaled).astype("int32")

    def draw(
        self,
        background_color: Tuple[int, int, int] = (255, 255, 255),
        max_frames: Optional[int] = None,
    ) -> Iterator[np.ndarray]:
        total = len(self.scaled_data_int)
        limit = total if max_frames is None else min(total, max_frames)
        background = np.full(
            (self.out_h, self.out_w, 3),
            fill_value=background_color,
            dtype="uint8",
        )
        for idx, (frame, conf) in enumerate(
            zip(self.scaled_data_int, self.pose.body.confidence)
        ):
            if idx >= limit:
                break
            yield self._draw_frame(frame, conf, img=background.copy())


def render_pose_to_video(
    pose: Pose,
    output_path: str | Path,
    out_w: Optional[int] = 640,
    out_h: Optional[int] = 360,
    background_color: Tuple[int, int, int] = (255, 255, 255),
) -> Path:
    """Render a `Pose` object to an MP4 video file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out_w is not None and out_h is not None:
        visualizer = PoseVisualizerCustom(pose, out_w=out_w, out_h=out_h)
    else:
        visualizer = PoseVisualizer(pose)
    visualizer.save_video(str(out), visualizer.draw(background_color=background_color))
    return out
