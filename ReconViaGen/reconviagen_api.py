import os

# Must be set before importing torch — switches CUDA allocator to expandable
# segments (VMM-backed), which allows much finer-grained memory return to the
# driver after empty_cache().  Without this, PyTorch holds large fixed-size
# pool blocks that cannot be partially released, causing nvidia-smi to show
# far more VRAM used than torch.cuda.memory_allocated() reports.
os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "expandable_segments:True,max_split_size_mb:512",
)

import shutil
import tempfile
import uuid
import gc
import asyncio
import datetime
import time
from dataclasses import dataclass
import logging
import logging.handlers
import torch
import numpy as np
import imageio
from PIL import Image
from typing import Any, Literal, Optional

# --- 1. 環境變數設定 (必須在所有 import 之前) ---
os.environ['SPCONV_ALGO'] = 'native'

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
import pynvml

# --- ReconViaGen 特有的 Imports ---
from trellis.pipelines import TrellisVGGTTo3DPipeline
from trellis.utils import render_utils, postprocessing_utils

# =============================================================================
# Logging 設定
# =============================================================================

os.makedirs("/app/logs", exist_ok=True)


class TaiwanFormatter(logging.Formatter):
    """自訂 Formatter，固定使用 UTC+8 (台灣時間)，不依賴系統時區。"""
    _TZ = datetime.timezone(datetime.timedelta(hours=8))

    def formatTime(self, record, datefmt=None):
        dt = datetime.datetime.fromtimestamp(record.created, tz=self._TZ)
        if datefmt:
            return dt.strftime(datefmt)
        return dt.strftime("%Y-%m-%d %H:%M:%S") + f",{record.msecs:03.0f}"


class HealthCheckFilter(logging.Filter):
    """過濾 uvicorn.access 裡的 GET /health，防止 log 刷屏。"""
    def filter(self, record):
        return "GET /health" not in record.getMessage()


def _rotating_file_handler(filename: str, formatter: logging.Formatter) -> logging.Handler:
    handler = logging.handlers.TimedRotatingFileHandler(
        f"/app/logs/{filename}",
        when="midnight",
        interval=1,
        backupCount=14,
        encoding="utf-8",
    )
    handler.setFormatter(formatter)
    return handler


# Formatters
_fmt = TaiwanFormatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
_access_fmt = TaiwanFormatter("%(asctime)s %(message)s")

# app logger — 業務邏輯，同時輸出到 stdout + app.log
app_logger = logging.getLogger("app")
app_logger.setLevel(logging.DEBUG)
app_logger.propagate = False
app_logger.addHandler(_rotating_file_handler("app.log", _fmt))
app_logger.addHandler(logging.StreamHandler())

# uvicorn.access logger — 過濾 /health + 寫入 access.log
_uvicorn_access = logging.getLogger("uvicorn.access")
_uvicorn_access.addFilter(HealthCheckFilter())
_uvicorn_access.addHandler(_rotating_file_handler("access.log", _access_fmt))

# uvicorn logger — server 啟動/錯誤，寫入 uvicorn.log
_uvicorn = logging.getLogger("uvicorn")
_uvicorn.addHandler(_rotating_file_handler("uvicorn.log", _fmt))

# =============================================================================

VALID_MULTIIMAGE_ALGOS = {'multidiffusion', 'stochastic'}

app = FastAPI(title="ReconViaGen API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Per-IP rate limiting (slowapi)
#
# Inference endpoints  : 15/minute
# Download endpoints   : 120/minute
# Health               : unlimited
# ---------------------------------------------------------------------------
_limiter = Limiter(key_func=get_remote_address, default_limits=[])
app.state.limiter = _limiter
app.add_middleware(SlowAPIMiddleware)


async def _rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    return JSONResponse(
        status_code=429,
        content={"detail": {"error_code": "RATE_LIMITED", "message": f"Rate limit exceeded: {exc.detail}"}},
        headers={"Retry-After": "60"},
    )


app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

OUTPUT_DIR = tempfile.mkdtemp()
app_logger.info(f"Output directory: {OUTPUT_DIR}")

# --- 全局模型變數 ---
pipeline = None

# ---------------------------------------------------------------------------
# Job store
# ---------------------------------------------------------------------------
@dataclass
class JobRecord:
    job_id: str
    status: str          # "queued" | "processing" | "completed" | "failed"
    created_at: datetime.datetime
    result: Optional[Any] = None
    error: Optional[dict] = None
    output_dir: Optional[str] = None

_jobs: dict[str, JobRecord] = {}


# ---------------------------------------------------------------------------
# GPU request queue (single queue — ReconViaGen has one model)
# ---------------------------------------------------------------------------
QUEUE_MAX_SIZE: int = int(os.environ.get("QUEUE_MAX_SIZE", "5"))

_infer_queue: asyncio.Queue = asyncio.Queue(maxsize=QUEUE_MAX_SIZE)
_gpu_semaphore = asyncio.Semaphore(1)
_gpu_processing: bool = False


async def _gpu_worker_loop() -> None:
    """Single GPU worker: serialises all inference tasks through the Semaphore."""
    global _gpu_processing
    while True:
        job_id, sync_fn = await _infer_queue.get()
        async with _gpu_semaphore:
            _gpu_processing = True
            _jobs[job_id].status = "processing"
            try:
                result = await run_in_threadpool(sync_fn)
                _jobs[job_id].status = "completed"
                _jobs[job_id].result = result
            except Exception as exc:
                error_msg = str(exc)
                _jobs[job_id].status = "failed"
                _jobs[job_id].error = {"error_code": "INFERENCE_ERROR", "message": error_msg}
            finally:
                _gpu_processing = False
                _infer_queue.task_done()


async def _submit_to_gpu_worker(sync_fn: Any, request_id: str, req_dir: str) -> int:
    """Enqueue an inference job and return its 1-based queue position.

    Raises HTTPException(429) if the queue is full.
    Creates a JobRecord in _jobs with status='queued'.
    """
    if _infer_queue.full():
        raise HTTPException(
            status_code=429,
            detail={"error_code": "QUEUE_FULL", "message": "Server busy, please retry later"},
            headers={"Retry-After": "30"},
        )
    if not _check_vram_available(limit_gb=88.0):
        raise HTTPException(
            status_code=503,
            detail={"error_code": "VRAM_LIMIT_EXCEEDED", "message": "GPU memory limit reached, please retry later"},
            headers={"Retry-After": "30"},
        )
    _jobs[request_id] = JobRecord(
        job_id=request_id,
        status="queued",
        created_at=datetime.datetime.now(),
        output_dir=req_dir,
    )
    await _infer_queue.put((request_id, sync_fn))
    return _infer_queue.qsize()


async def _cleanup_loop() -> None:
    """Periodically delete completed/failed jobs older than 90 minutes."""
    while True:
        await asyncio.sleep(30 * 60)
        cutoff = datetime.datetime.now() - datetime.timedelta(minutes=90)
        to_delete = [
            jid for jid, job in list(_jobs.items())
            if job.status in ("completed", "failed") and job.created_at < cutoff
        ]
        for jid in to_delete:
            job = _jobs.pop(jid, None)
            if job and job.output_dir:
                shutil.rmtree(job.output_dir, ignore_errors=True)
        if to_delete:
            app_logger.info(f"[TTL Cleanup] Removed {len(to_delete)} expired job(s)")


# =============================================================================
# GPU 記憶體追蹤
# =============================================================================

def log_gpu_memory(label: str):
    if not torch.cuda.is_available():
        return
    alloc = torch.cuda.memory_allocated() / 1024**3
    rsvd  = torch.cuda.memory_reserved()  / 1024**3
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info   = pynvml.nvmlDeviceGetMemoryInfo(handle)
        driver = info.used / 1024**3
    except Exception:
        driver = -1.0
    app_logger.info(
        f"GPU memory [{label}]: "
        f"torch_alloc={alloc:.2f} GB  "
        f"torch_rsvd={rsvd:.2f} GB  "
        f"driver_used={driver:.2f} GB"
    )


def flush_gpu() -> None:
    """Clear cuBLAS/cuDNN workspaces and return free blocks to the driver.

    empty_cache() alone only reclaims PyTorch's allocator cache.
    _cuda_clearCublasWorkspaces() additionally clears the workspace memory
    that cuBLAS allocates directly from the driver — the primary source of
    accumulating VRAM across repeated inference calls.
    """
    gc.collect()
    gc.collect()
    if not torch.cuda.is_available():
        return
    torch.cuda.synchronize()
    try:
        torch._C._cuda_clearCublasWorkspaces()
    except Exception:
        pass
    torch.cuda.empty_cache()
    torch.cuda.empty_cache()  # second pass after cuBLAS blocks are returned
    log_gpu_memory("after flush")


def _check_vram_available(limit_gb: float) -> bool:
    """Return True if used VRAM on GPU 0 is below limit_gb. Fail-open on errors."""
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        used_gb = info.used / 1024 ** 3
        return used_gb < limit_gb
    except Exception:
        return True  # nvml unavailable — let the request through


# =============================================================================
# Model Loading
# =============================================================================

def ensure_model_loaded():
    """
    檢查模型是否已載入，若未載入則執行載入動作。
    此函式應在 GPU worker 的 ThreadPoolExecutor 內執行。
    """
    global pipeline
    if pipeline is None:
        app_logger.info("[Lazy Load] 偵測到模型尚未載入，正在初始化 ReconViaGen 模型...")
        log_gpu_memory("before model load")
        try:
            loaded_pipeline = TrellisVGGTTo3DPipeline.from_pretrained("esther11/trellis-vggt-v0-2")
            loaded_pipeline.cuda()
            loaded_pipeline.VGGT_model.cuda()
            loaded_pipeline.birefnet_model.cuda()

            pipeline = loaded_pipeline
            log_gpu_memory("model loaded")
            app_logger.info("[Lazy Load] 模型載入完成！")
        except Exception as e:
            app_logger.error(f"模型載入失敗: {e}")
            raise RuntimeError(f"Model loading failed: {e}")


# =============================================================================
# Lifecycle
# =============================================================================

@app.on_event("startup")
async def _start_gpu_worker():
    asyncio.create_task(_gpu_worker_loop())
    asyncio.create_task(_cleanup_loop())
    app_logger.info(f"GPU worker started (queue maxsize={QUEUE_MAX_SIZE})")

@app.on_event("shutdown")
async def cleanup():
    try:
        shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
    except Exception:
        pass


# =============================================================================
# Health
# =============================================================================

@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "model_loaded": pipeline is not None,
        "gpu_busy": _gpu_processing,
        "queue_size": _infer_queue.qsize(),
        "queue_capacity": QUEUE_MAX_SIZE,
        "active_jobs": len(_jobs),
    }


# =============================================================================
# Internal pipeline helper
# =============================================================================

def _build_pipeline_sync(images, request_id, output_dir, seed, simplify, texture_size,
                          ss_guidance_strength, ss_sampling_steps,
                          slat_guidance_strength, slat_sampling_steps,
                          multiimage_algo):
    """Return a synchronous callable that runs the full pipeline for one request.

    The returned function runs inside ThreadPoolExecutor via the GPU worker.
    It returns the result dict that will be stored in _jobs[request_id].result.
    """
    def run_all_sync():
        global pipeline

        try:
            return _run_all_sync_inner()
        except Exception:
            # On any inference failure, flush GPU to prevent VRAM from
            # accumulating across retried or subsequent requests.
            flush_gpu()
            raise

    def _run_all_sync_inner():
        global pipeline

        ensure_model_loaded()
        app_logger.info(f"開始處理請求 {request_id}")

        model_vram_gb = torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        app_logger.info(f"[Step 1] 正在執行去背與預處理... (數量: {len(images)})")
        processed_images = []
        for img in images:
            img = img.convert("RGBA")
            proc_img = pipeline.preprocess_image(img)
            processed_images.append(proc_img)

        app_logger.info(f"預處理完成，圖片尺寸: {processed_images[0].size}")

        app_logger.info("[Step 2] 開始 3D 生成...")
        outputs, _, _ = pipeline.run(
            image=processed_images,
            seed=seed,
            formats=["gaussian", "mesh"],
            preprocess_image=False,
            sparse_structure_sampler_params={
                "steps": ss_sampling_steps,
                "cfg_strength": ss_guidance_strength,
            },
            slat_sampler_params={
                "steps": slat_sampling_steps,
                "cfg_strength": slat_guidance_strength,
            },
            mode=multiimage_algo,
        )

        if torch.cuda.is_available():
            peak_gb = torch.cuda.max_memory_allocated() / 1024**3
            curr_gb = torch.cuda.memory_allocated() / 1024**3
            app_logger.info(
                f"GPU memory [3D generation done]: "
                f"model_weights={model_vram_gb:.2f} GB  "
                f"inference_peak={peak_gb:.2f} GB  "
                f"inference_overhead={peak_gb - model_vram_gb:.2f} GB  "
                f"current_after={curr_gb:.2f} GB"
            )

        video_gs = render_utils.render_video(outputs['gaussian'][0], num_frames=120)['color']
        video_gs_path = os.path.join(output_dir, "gs.mp4")
        imageio.mimsave(video_gs_path, video_gs, fps=15)

        video_mesh = render_utils.render_video(outputs['mesh'][0], num_frames=120)['normal']
        video_mesh_path = os.path.join(output_dir, "mesh.mp4")
        imageio.mimsave(video_mesh_path, video_mesh, fps=15)

        video_rf_path = os.path.join(output_dir, "rf.mp4")
        shutil.copy(video_gs_path, video_rf_path)

        gs = outputs['gaussian'][0]
        mesh = outputs['mesh'][0]
        glb = postprocessing_utils.to_glb(gs, mesh, simplify=simplify, texture_size=texture_size, verbose=False)
        glb_path = os.path.join(output_dir, "output.glb")
        glb.export(glb_path)

        ply_path = os.path.join(output_dir, "output.ply")
        gs.save_ply(ply_path)

        flush_gpu()

        return {
            "gaussian_video": f"/download/{request_id}/gs.mp4",
            "radiance_video": f"/download/{request_id}/rf.mp4",
            "mesh_video": f"/download/{request_id}/mesh.mp4",
            "glb_file": f"/download/{request_id}/output.glb",
            "ply_file": f"/download/{request_id}/output.ply",
        }

    return run_all_sync


# =============================================================================
# Endpoints
# =============================================================================

@app.post("/generate-single")
@_limiter.limit("15/minute")
async def generate_single_image(
    request: Request,
    file: UploadFile = File(...),
    seed: int = 0,
    simplify: float = 0.95,
    texture_size: int = 1024,
    ss_guidance_strength: float = 7.5,
    ss_sampling_steps: int = 30,
    slat_guidance_strength: float = 3.0,
    slat_sampling_steps: int = 12,
):
    request_id = str(uuid.uuid4())
    req_dir = os.path.join(OUTPUT_DIR, request_id)
    os.makedirs(req_dir, exist_ok=True)

    input_path = os.path.join(req_dir, "input.png")
    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    image = Image.open(input_path)
    sync_fn = _build_pipeline_sync(
        images=[image], request_id=request_id, output_dir=req_dir,
        seed=seed, simplify=simplify, texture_size=texture_size,
        ss_guidance_strength=ss_guidance_strength, ss_sampling_steps=ss_sampling_steps,
        slat_guidance_strength=slat_guidance_strength, slat_sampling_steps=slat_sampling_steps,
        multiimage_algo="stochastic",
    )
    try:
        queue_pos = await _submit_to_gpu_worker(sync_fn, request_id, req_dir)
    except HTTPException:
        shutil.rmtree(req_dir, ignore_errors=True)
        raise
    app_logger.info(f"[Single] id={request_id} queued at position {queue_pos}")
    return {"job_id": request_id, "status": "queued", "queue_position": queue_pos}


@app.post("/generate-batch")
@_limiter.limit("15/minute")
async def generate_batch_images(
    request: Request,
    files: list[UploadFile] = File(...),
    seed: int = 0,
    simplify: float = 0.95,
    texture_size: int = 1024,
    ss_guidance_strength: float = 7.5,
    ss_sampling_steps: int = 30,
    slat_guidance_strength: float = 3.0,
    slat_sampling_steps: int = 12,
):
    """
    Batch Mode: accepts multiple images, processes each sequentially.
    The entire batch is one job — poll GET /jobs/{job_id} for results.

    Result shape when completed:
      {"total_count": N, "succeeded": N, "failed": N, "results": [...]}
    """
    if len(files) < 1:
        raise HTTPException(status_code=400, detail="請至少上傳一張圖片")

    batch_request_id = str(uuid.uuid4())
    batch_dir = os.path.join(OUTPUT_DIR, batch_request_id)
    os.makedirs(batch_dir, exist_ok=True)

    # Save all uploaded files up-front (can't read UploadFile inside threadpool)
    items: list[tuple[str, str, Image.Image, str]] = []
    for i, file in enumerate(files):
        item_id = f"{batch_request_id}_item_{i}"
        item_dir = os.path.join(OUTPUT_DIR, item_id)
        os.makedirs(item_dir, exist_ok=True)
        input_path = os.path.join(item_dir, "input.png")
        with open(input_path, "wb") as buf:
            shutil.copyfileobj(file.file, buf)
        items.append((item_id, item_dir, Image.open(input_path), file.filename or f"image_{i}"))

    def run_batch_sync():
        batch_results = []
        app_logger.info(f"[Batch Start] job={batch_request_id} count={len(items)}")
        for item_id, item_dir, image, original_filename in items:
            app_logger.info(f"  Processing: {original_filename}")
            try:
                sync_fn = _build_pipeline_sync(
                    images=[image], request_id=item_id, output_dir=item_dir,
                    seed=seed, simplify=simplify, texture_size=texture_size,
                    ss_guidance_strength=ss_guidance_strength, ss_sampling_steps=ss_sampling_steps,
                    slat_guidance_strength=slat_guidance_strength, slat_sampling_steps=slat_sampling_steps,
                    multiimage_algo="stochastic",
                )
                result = sync_fn()
                result["original_filename"] = original_filename
                result["status"] = "success"
                batch_results.append(result)
            except Exception as e:
                app_logger.error(f"  [{original_filename}] failed: {e}")
                batch_results.append({
                    "original_filename": original_filename,
                    "status": "failed",
                    "error": str(e),
                })
        succeeded = sum(1 for r in batch_results if r.get("status") == "success")
        app_logger.info(f"[Batch End] job={batch_request_id} succeeded={succeeded}/{len(items)}")
        return {
            "total_count": len(items),
            "succeeded": succeeded,
            "failed": len(items) - succeeded,
            "results": batch_results,
        }

    try:
        queue_pos = await _submit_to_gpu_worker(run_batch_sync, batch_request_id, batch_dir)
    except HTTPException:
        shutil.rmtree(batch_dir, ignore_errors=True)
        raise
    app_logger.info(f"[Batch] id={batch_request_id} queued at position {queue_pos}")
    return {"job_id": batch_request_id, "status": "queued", "queue_position": queue_pos}


@app.post("/generate-multi")
@_limiter.limit("15/minute")
async def generate_multi_image(
    request: Request,
    files: list[UploadFile] = File(...),
    seed: int = 0,
    simplify: float = 0.95,
    texture_size: int = 1024,
    ss_guidance_strength: float = 7.5,
    ss_sampling_steps: int = 30,
    slat_guidance_strength: float = 3.0,
    slat_sampling_steps: int = 12,
    multiimage_algo: str = "multidiffusion"
):
    if multiimage_algo not in VALID_MULTIIMAGE_ALGOS:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid multiimage_algo '{multiimage_algo}'. Must be one of: {sorted(VALID_MULTIIMAGE_ALGOS)}",
        )
    if len(files) < 1:
        raise HTTPException(status_code=400, detail="請至少上傳一張圖片")

    request_id = str(uuid.uuid4())
    req_dir = os.path.join(OUTPUT_DIR, request_id)
    os.makedirs(req_dir, exist_ok=True)

    loaded_images = []
    for i, file in enumerate(files):
        file_path = os.path.join(req_dir, f"input_{i}.png")
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        loaded_images.append(Image.open(file_path))

    sync_fn = _build_pipeline_sync(
        images=loaded_images, request_id=request_id, output_dir=req_dir,
        seed=seed, simplify=simplify, texture_size=texture_size,
        ss_guidance_strength=ss_guidance_strength, ss_sampling_steps=ss_sampling_steps,
        slat_guidance_strength=slat_guidance_strength, slat_sampling_steps=slat_sampling_steps,
        multiimage_algo=multiimage_algo,
    )
    try:
        queue_pos = await _submit_to_gpu_worker(sync_fn, request_id, req_dir)
    except HTTPException:
        shutil.rmtree(req_dir, ignore_errors=True)
        raise
    app_logger.info(f"[Multi] id={request_id} queued at position {queue_pos}")
    return {"job_id": request_id, "status": "queued", "queue_position": queue_pos}


# =============================================================================
# Jobs: polling endpoint
# =============================================================================

@app.get("/jobs/{job_id}")
async def get_job_status(job_id: str):
    """Poll for job status. Returns 404 if job_id is unknown or has expired."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(
            status_code=404,
            detail={"error_code": "JOB_NOT_FOUND", "message": f"Job {job_id} not found or expired"},
        )

    queue_position = None
    if job.status == "queued":
        for i, item in enumerate(list(_infer_queue._queue)):
            if item[0] == job_id:
                queue_position = i + 1
                break

    return {
        "job_id": job.job_id,
        "status": job.status,
        "queue_position": queue_position,
        "created_at": job.created_at.isoformat(),
        "result": job.result,
        "error": job.error,
    }


# =============================================================================
# Download
# =============================================================================

@app.get("/download/{request_id}/{file_name}")
@_limiter.limit("120/minute")
async def download_file(request: Request, request_id: str, file_name: str):
    file_path = os.path.join(OUTPUT_DIR, request_id, file_name)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="找不到文件")

    media_type = 'application/octet-stream'
    if file_name.endswith('.mp4'):
        media_type = 'video/mp4'
    elif file_name.endswith('.glb'):
        media_type = 'model/gltf-binary'

    return FileResponse(file_path, media_type=media_type, filename=file_name)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=52069)
