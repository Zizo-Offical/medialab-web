from pathlib import Path
import shutil
import time
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from bg_remover_engine import LightBackgroundRemover
from upscaler_engine import LightImageUpscaler

BASE_DIR = Path(__file__).resolve().parent
TEMP_DIR = BASE_DIR / "temp"
UPLOAD_DIR = TEMP_DIR / "uploads"
OUTPUT_DIR = TEMP_DIR / "outputs"
TEMPLATES_DIR = BASE_DIR / "templates"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB limit for lightweight free hosting
TEMP_TTL_SECONDS = 15 * 60           # Auto-clean files older than 15 minutes

app = FastAPI(title="MediaLab Web — Upscaler & BG Remover")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

upscaler = LightImageUpscaler(engine="auto", profile="balanced")
bg_remover = LightBackgroundRemover(model_name="u2netp")


def cleanup_expired_files() -> None:
    cutoff = time.time() - TEMP_TTL_SECONDS
    for folder in (UPLOAD_DIR, OUTPUT_DIR):
        for item in folder.iterdir():
            try:
                if item.is_file() and item.stat().st_mtime < cutoff:
                    item.unlink()
            except Exception:
                pass


async def save_upload_safely(file: UploadFile, in_path: Path) -> None:
    total_bytes = 0
    try:
        with open(in_path, "wb") as f:
            while True:
                chunk = await file.read(512 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="File is too large (maximum allowed size is 10 MB).",
                    )
                f.write(chunk)
    except HTTPException:
        in_path.unlink(missing_ok=True)
        raise


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    cleanup_expired_files()
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/api/upscale")
async def upscale_image_api(
    file: UploadFile = File(...),
    preset: str = Form("2K"),
    engine: str = Form("auto"),
    profile: str = Form("balanced"),
):
    cleanup_expired_files()

    original_name = Path(file.filename or "image.png").name
    ext = Path(original_name).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported format. Please upload PNG, JPG, JPEG, WEBP, or BMP.",
        )

    job_id = uuid.uuid4().hex[:10]
    in_path = UPLOAD_DIR / f"{job_id}_{original_name}"
    out_ext = ".png" if ext == ".png" else (".webp" if ext == ".webp" else ".jpg")
    out_path = OUTPUT_DIR / f"{job_id}_upscaled{out_ext}"

    await save_upload_safely(file, in_path)
    valid_preset = preset if preset in {"1080p", "1440p", "2K", "4K"} else "2K"

    try:
        result = upscaler.upscale_image(
            input_path=str(in_path),
            output_path=str(out_path),
            preset=valid_preset,
            engine=engine,
            profile=profile,
        )
    except Exception as exc:
        out_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Upscaling failed: {exc}") from exc
    finally:
        in_path.unlink(missing_ok=True)

    return {
        "output_url": f"/outputs/{out_path.name}",
        "download_name": f"{Path(original_name).stem}_{valid_preset}{out_ext}",
        "original_resolution": result["original_resolution"],
        "output_resolution": result["output_resolution"],
        "engine": result["engine"],
        "profile": result["profile"],
    }


@app.post("/api/remove-bg")
async def remove_bg_api(
    file: UploadFile = File(...),
    model_name: str = Form("u2netp"),
):
    cleanup_expired_files()

    original_name = Path(file.filename or "image.png").name
    ext = Path(original_name).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported format. Please upload PNG, JPG, JPEG, WEBP, or BMP.",
        )

    job_id = uuid.uuid4().hex[:10]
    in_path = UPLOAD_DIR / f"{job_id}_{original_name}"
    out_path = OUTPUT_DIR / f"{job_id}_nobg.png"

    await save_upload_safely(file, in_path)

    try:
        result = bg_remover.remove_background(
            input_path=str(in_path),
            output_path=str(out_path),
            model_name=model_name,
        )
    except Exception as exc:
        out_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Background removal failed: {exc}") from exc
    finally:
        in_path.unlink(missing_ok=True)

    return {
        "output_url": f"/outputs/{out_path.name}",
        "download_name": f"{Path(original_name).stem}_nobg.png",
        "original_resolution": result["original_resolution"],
        "output_resolution": result["output_resolution"],
        "engine": result["engine"],
    }


@app.get("/api/download/{filename}")
async def download_output(filename: str, download_name: str = "output.png"):
    safe_file = Path(filename).name
    target = OUTPUT_DIR / safe_file
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Processed image expired or not found.")

    return FileResponse(
        path=str(target),
        filename=Path(download_name).name,
        media_type="application/octet-stream",
    )


@app.post("/api/clear-temp")
async def clear_temp_files():
    for folder in (UPLOAD_DIR, OUTPUT_DIR):
        for item in folder.iterdir():
            try:
                if item.is_file():
                    item.unlink()
                elif item.is_dir():
                    shutil.rmtree(item)
            except Exception:
                pass
    return {"status": "cleared"}
if __name__ == "__main__":
    import os
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port)