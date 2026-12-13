"""Integration tests for pose stitching, normalization, interpolation, and video rendering."""

from pathlib import Path

import cv2
import numpy as np

from vsl.config import SAMPLE_POSE_DIR
from vsl.pipeline import Text2SignPipeline
from vsl.pose.interpolation import interpolate_pose_fps
from vsl.pose.stitching import hold_last_frame, merge_pose_files, smooth_transition
from vsl.pose.visualizer import render_pose_to_video


def test_smooth_transition_and_hold_shapes():
    a = np.zeros((1, 5, 3), dtype=np.float32)
    b = np.ones((1, 5, 3), dtype=np.float32)
    trans = smooth_transition(a, b, steps=4)
    assert trans.shape == (4, 1, 5, 3)
    assert np.allclose(trans[0], 0.2)
    assert np.allclose(trans[-1], 0.8)

    data = np.arange(30, dtype=np.float32).reshape(2, 1, 5, 3)
    conf = np.ones((2, 1, 5), dtype=np.float32)
    h_data, h_conf = hold_last_frame(data, conf, hold=3)
    assert h_data.shape == (3, 1, 5, 3)
    assert h_conf.shape == (3, 1, 5)


def test_merge_and_render_non_blank_video(tmp_path: Path):
    out_pose = tmp_path / "chao_ban.pose"
    out_video = tmp_path / "chao_ban.mp4"

    merged = merge_pose_files(
        video_ids=["W00489", "W00110N"],
        pose_dir=SAMPLE_POSE_DIR,
        output_path=out_pose,
        normalize=True,
    )
    assert merged is not None
    assert out_pose.is_file() and out_pose.stat().st_size > 0

    render_pose_to_video(merged, out_video, out_w=640, out_h=360)
    assert out_video.is_file() and out_video.stat().st_size > 1000

    cap = cv2.VideoCapture(str(out_video))
    ret, frame = cap.read()
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    assert ret is True
    assert frame.shape == (360, 640, 3)
    assert frame_count > 10
    assert frame.min() < 240, "Rendered skeleton frame appears completely blank!"


def test_pipeline_skip_grammar_out_of_the_box(tmp_path: Path):
    pipeline = Text2SignPipeline(
        pose_dir=SAMPLE_POSE_DIR,
        load_grammar=False,
        load_semantic=False,
    )
    res = pipeline.translate(
        text="Chào bạn",
        output_pose=tmp_path / "out.pose",
        output_video=tmp_path / "out.mp4",
        search_mode="greedy",
        skip_grammar=True,
    )
    assert res.video_ids == ["W00489", "W00110N"]
    assert res.video_path is not None and res.video_path.is_file()


def test_pose_interpolation(tmp_path: Path):
    out_video = tmp_path / "interp.mp4"
    pose = interpolate_pose_fps(
        SAMPLE_POSE_DIR / "chao.pose",
        target_fps=24,
        output_video=out_video,
    )
    assert len(pose.body.data) > 0
    assert out_video.is_file() and out_video.stat().st_size > 1000
