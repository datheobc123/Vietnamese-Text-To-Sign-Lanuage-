"""Pose stitching, normalization, temporal interpolation, and skeleton video rendering."""

from vsl.pose.interpolation import interpolate_pose_fps
from vsl.pose.stitching import hold_last_frame, merge_pose_files, smooth_transition
from vsl.pose.visualizer import PoseVisualizerCustom, render_pose_to_video

__all__ = [
    "smooth_transition",
    "hold_last_frame",
    "merge_pose_files",
    "PoseVisualizerCustom",
    "render_pose_to_video",
    "interpolate_pose_fps",
]
