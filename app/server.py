"""FastAPI Web Application for Vietnamese Text-to-Sign Language (VSL) Translation."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from vsl.config import (
    HOST,
    MODEL_DIR,
    PORT,
    RESULTS_DIR,
    STATIC_DIR,
    describe_environment,
    has_model_weights,
)
from vsl.pipeline import Text2SignPipeline

pipeline: Optional[Text2SignPipeline] = None


def clear_old_results(results_dir: Path) -> None:
    for file in results_dir.iterdir():
        if file.is_file() and file.name != ".gitkeep":
            try:
                file.unlink()
            except OSError as exc:
                print(f"[WARN] Could not remove {file.name}: {exc}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global pipeline
    print("=" * 64)
    print("Initializing VSL Text-to-Sign Web Application...")
    for key, val in describe_environment().items():
        print(f"  {key:18s}: {val}")
    print("=" * 64)

    try:
        pipeline = Text2SignPipeline(
            load_grammar=has_model_weights(MODEL_DIR),
            load_semantic=False,
        )
        if pipeline.grammar_converter is None:
            print(
                "[WARN] Fine-tuned ViT5 weights not found at VSL_MODEL_DIR; "
                "running in gloss-passthrough mode until weights are provided."
            )
    except Exception as exc:
        print(f"[ERROR] Failed to initialize Text2SignPipeline: {exc}")
        pipeline = None

    yield


app = FastAPI(
    title="Vietnamese Text-to-Sign Language (VSL) Translator",
    description="Reproducible Vietnamese Text -> VSL Gloss -> Skeletal Pose -> MP4 Web Application",
    version="1.0.0",
    lifespan=lifespan,
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/results", StaticFiles(directory=RESULTS_DIR), name="results")
templates = Jinja2Templates(directory=str(STATIC_DIR))


@app.get("/health")
async def health_check():
    return JSONResponse(
        content={
            "status": "ok" if pipeline is not None else "degraded",
            "pipeline_ready": pipeline is not None,
            "grammar_model_loaded": bool(pipeline and pipeline.grammar_converter is not None),
            "semantic_loaded": bool(pipeline and pipeline.retriever.semantic_ready),
            "environment": describe_environment(),
        }
    )


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/translate")
async def translate_text_to_sign(
    text: str = Form(...),
    search_mode: str = Form("greedy"),
):
    if pipeline is None:
        return JSONResponse(
            status_code=503,
            content={"error": "Translation pipeline is not initialized. Check server logs."},
        )

    cleaned = text.strip()
    if not cleaned:
        return JSONResponse(status_code=400, content={"error": "Please enter Vietnamese text."})

    if search_mode not in {"greedy", "hybrid"}:
        return JSONResponse(
            status_code=400,
            content={"error": "Invalid search_mode. Must be 'greedy' or 'hybrid'."},
        )

    try:
        clear_old_results(RESULTS_DIR)

        safe_id = (
            "".join(
                c if (c.isalnum() or c in ("_", "-")) else "_"
                for c in cleaned.lower().replace(" ", "_")
            )[:60].strip("_")
            or "translation"
        )
        output_pose = RESULTS_DIR / f"{safe_id}.pose"
        output_video = RESULTS_DIR / f"{safe_id}.mp4"

        result = pipeline.translate(
            text=cleaned,
            output_pose=output_pose,
            output_video=output_video,
            search_mode=search_mode,
        )

        if result.video_path is None or not result.video_path.is_file():
            return JSONResponse(
                status_code=422,
                content={
                    "error": (
                        "Could not render sign video because matching .pose files were not found "
                        f"in {pipeline.pose_dir}."
                    ),
                    "sign_grammar": result.gloss_text,
                    "video_ids": result.video_ids,
                },
            )

        return JSONResponse(
            content={
                "success": True,
                "original_text": result.original_text,
                "sign_grammar": result.gloss_text,
                "video_id": safe_id,
                "video_url": f"/results/{result.video_path.name}",
                "search_mode_used": result.search_mode,
                "matched_tokens": [
                    {
                        "source_span": m.source_span,
                        "matched_token": m.matched_token,
                        "video_id": m.video_id,
                        "match_type": m.match_type,
                        "score": round(m.score, 4),
                    }
                    for m in result.matches
                ],
            }
        )
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": str(exc)})


if __name__ == "__main__":
    uvicorn.run("app.server:app", host=HOST, port=PORT, reload=False)
