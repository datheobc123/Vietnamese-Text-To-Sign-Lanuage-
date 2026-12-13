"""End-to-end Vietnamese Text-to-Sign Language (VSL) translation pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from pose_format import Pose

from vsl.config import (
    FAISS_INDEX_PATH,
    GRAMMAR_PREFIX,
    MAPPING_FILE,
    MODEL_DIR,
    SEMANTIC_MODEL_PATH,
    SEMANTIC_THRESHOLD,
    SENTENCES_TXT_PATH,
    get_active_pose_dir,
    has_model_weights,
)
from vsl.grammar.converter import GrammarConverter
from vsl.pose.stitching import merge_pose_files
from vsl.pose.visualizer import render_pose_to_video
from vsl.retrieval.retriever import MatchRecord, SignRetriever


@dataclass
class TranslationResult:
    """Structured result returned by `Text2SignPipeline.translate`."""

    original_text: str
    gloss_text: str
    search_mode: str
    matches: List[MatchRecord] = field(default_factory=list)
    video_ids: List[str] = field(default_factory=list)
    pose_path: Optional[Path] = None
    video_path: Optional[Path] = None
    pose: Optional[Pose] = None


class Text2SignPipeline:
    """Unified Text -> Gloss -> Sign Retrieval -> Pose Stitching -> Video Rendering pipeline."""

    def __init__(
        self,
        mapping_file: Optional[str | Path] = None,
        pose_dir: Optional[str | Path] = None,
        model_dir: Optional[str | Path] = None,
        grammar_prefix: Optional[str] = None,
        semantic_model_path: Optional[str | Path] = None,
        faiss_index_path: Optional[str | Path] = None,
        sentences_txt_path: Optional[str | Path] = None,
        semantic_threshold: float = SEMANTIC_THRESHOLD,
        load_grammar: bool = True,
        load_semantic: bool = False,
    ) -> None:
        self.pose_dir = get_active_pose_dir(pose_dir)
        self.model_dir = Path(model_dir) if model_dir else MODEL_DIR
        self.grammar_prefix = GRAMMAR_PREFIX if grammar_prefix is None else grammar_prefix

        self.grammar_converter: Optional[GrammarConverter] = None
        if load_grammar and has_model_weights(self.model_dir):
            self.grammar_converter = GrammarConverter(
                model_dir=self.model_dir,
                prefix=self.grammar_prefix,
            )

        self.retriever = SignRetriever(
            mapping_file=mapping_file or MAPPING_FILE,
            semantic_model_path=semantic_model_path or SEMANTIC_MODEL_PATH,
            faiss_index_path=faiss_index_path or FAISS_INDEX_PATH,
            sentences_txt_path=sentences_txt_path or SENTENCES_TXT_PATH,
            semantic_threshold=semantic_threshold,
            load_semantic=load_semantic,
        )

    def translate(
        self,
        text: str,
        output_pose: Optional[str | Path] = None,
        output_video: Optional[str | Path] = None,
        search_mode: str = "greedy",
        skip_grammar: bool = False,
        hold_frames: int = 5,
        transition_steps: int = 6,
        normalize: bool = True,
        out_w: int = 640,
        out_h: int = 360,
    ) -> TranslationResult:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Input text must not be empty.")

        if skip_grammar or self.grammar_converter is None:
            gloss_text = cleaned
        else:
            gloss_text = self.grammar_converter.convert(cleaned)

        matches = self.retriever.retrieve_with_trace(gloss_text, search_mode=search_mode)
        video_ids = [m.video_id for m in matches]

        pose: Optional[Pose] = None
        pose_out = Path(output_pose) if output_pose else None
        video_out = Path(output_video) if output_video else None

        if video_ids:
            pose = merge_pose_files(
                video_ids=video_ids,
                pose_dir=self.pose_dir,
                output_path=pose_out,
                hold_frames=hold_frames,
                transition_steps=transition_steps,
                normalize=normalize,
            )
            if pose is not None and video_out is not None:
                render_pose_to_video(pose, video_out, out_w=out_w, out_h=out_h)

        return TranslationResult(
            original_text=cleaned,
            gloss_text=gloss_text,
            search_mode=search_mode,
            matches=matches,
            video_ids=video_ids,
            pose_path=pose_out if (pose is not None and pose_out is not None) else None,
            video_path=video_out
            if (pose is not None and video_out is not None and video_out.is_file())
            else None,
            pose=pose,
        )
