
# import os
# import shutil
# import tempfile
# import uuid
# import trimesh
# from fastapi import FastAPI, File, UploadFile, HTTPException
# from fastapi.responses import FileResponse
# from fastapi.middleware.cors import CORSMiddleware
# import uvicorn
# import argparse

# import traceback 

# # Import AutoMask from the provided script
# try:
#     from auto_mask import AutoMask
# except ImportError as e:
#     print(f"Warning: Could not import AutoMask. Dependencies might be missing. Error: {e}")
#     AutoMask = None

# app = FastAPI()

# # CORS configuration
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# # Configuration
# OUTPUT_DIR = tempfile.mkdtemp()
# OS_SEPARATOR = os.sep

# # Global model instance
# auto_mask_model = None

# @app.on_event("startup")
# async def load_model():
#     global auto_mask_model
#     if AutoMask is None:
#         print("❌ AutoMask class not available. Service will not function correctly.")
#         return

#     # Check for checkpoint
#     # ckpt_path = os.getenv("P3SAM_CHECKPOINT", "weights/last.ckpt")
#     ckpt_path=None
#     # if not os.path.exists(ckpt_path):
#     #     print(f"⚠️ Checkpoint not found at {ckpt_path}. Model loading might fail.")
#         # We allow startup even if model fails, but requests will error
    
#     try:
#         # Initialize AutoMask
#         # Note: AutoMask __init__ expects ckpt_path
#         # We assume defaults for other params as per auto_mask.py logic
#         print(f"Loading P3SAM model from {ckpt_path}...")
#         auto_mask_model = AutoMask(
#             ckpt_path=ckpt_path,
#             point_num=100000,
#             prompt_num=400,
#             threshold=0.95,
#             post_process=True
#         )
#         print("✅ P3SAM model loaded successfully.")
#     except Exception as e:
#         # print(f"❌ Failed to load P3SAM model: {e}")
#         print(f"❌ Failed to load P3SAM model. 真正的錯誤如下：")
#         print(f"Error Type: {type(e).__name__}")
#         print(f"Error Message: {e}")
#         traceback.print_exc()  # 這行最重要，它會印出哪一行掛掉

# @app.post("/segment")
# async def segment_3d(file: UploadFile = File(...)):
#     """
#     Accepts a .glb/.ply/.obj file, runs P3-SAM segmentation, 
#     and returns a .glb file (scene with segmented parts).
#     """
#     if auto_mask_model is None:
#         raise HTTPException(status_code=503, detail="Segmentation model is not loaded.")

#     request_id = str(uuid.uuid4())
#     job_dir = os.path.join(OUTPUT_DIR, request_id)
#     os.makedirs(job_dir, exist_ok=True)

#     input_filename = file.filename or "input.glb"
#     input_path = os.path.join(job_dir, input_filename)
#     output_glb_path = os.path.join(job_dir, "segmented_output_parts.glb")

#     try:
#         # Save uploaded file
#         with open(input_path, "wb") as buffer:
#             shutil.copyfileobj(file.file, buffer)
        
#         # Load mesh using trimesh
#         # auto_mask.py expects a trimesh object
#         print("✅ Model loaded.")
#         mesh = trimesh.load(input_path, force='mesh')

#         # Run prediction
#         # predict_aabb returns aabb, face_ids, mesh
#         # It also saves files to save_path if provided
#         print("✅ P3SAM model Start do segmentation.")
#         await run_in_threadpool(
#             auto_mask_model.predict_aabb,
#             mesh,
#             save_path=job_dir,
#             save_mid_res=False, # Don't flood with debug files
#             show_info=True,
#             clean_mesh_flag=True
#         )
#         print("✅ Segmentation Done")

#         # auto_mask.py logic (lines 1341-1350 in the provided file) 
#         # exports "auto_mask_mesh_final_parts.glb" if save_path is present.
#         # Let's verify if that file exists, or the output_path logic in the script.
#         # Looking at auto_mask.py:
#         # parts_scene_path = os.path.join(save_path, "auto_mask_mesh_final_parts.glb")
        
#         expected_output = os.path.join(job_dir, "auto_mask_mesh_final_parts.glb")
        
#         if not os.path.exists(expected_output):
#             # Fallback: maybe it saved as something else or we returned it?
#             # predict_aabb returns (aabb, final_face_ids, mesh)
#             # We could export it manually if the script didn't.
#             # But the logic I saw in auto_mask.py had the export.
#             raise HTTPException(status_code=500, detail="Model finished but output file was not found.")

#         # Rename to generic name for download
#         shutil.move(expected_output, output_glb_path)

#         return {
#             "segmented_glb": f"/download/{request_id}/segmented_output_parts.glb",
#             "request_id": request_id
#         }

#     except Exception as e:
#         print(f"Segmentation Error: {e}")
#         raise HTTPException(status_code=500, detail=str(e))

# @app.get("/download/{request_id}/{file_name}")
# async def download_file(request_id: str, file_name: str):
#     print("✅ Download Model")
#     file_path = os.path.join(OUTPUT_DIR, request_id, file_name)
#     if not os.path.exists(file_path):
#         raise HTTPException(status_code=404, detail="File not found")
#     return FileResponse(file_path, media_type='application/octet-stream', filename=file_name)

# @app.on_event("shutdown")
# async def cleanup():
#     shutil.rmtree(OUTPUT_DIR, ignore_errors=True)

# # Async helper to run blocking code 
# from starlette.concurrency import run_in_threadpool

# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=5001)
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

import io
import random
import shutil
import sys
import threading
import tempfile
import uuid
import trimesh
import gc  # 引入 garbage collection
import re
import numpy as np
import torch # 引入 torch 以控制顯存
import asyncio
import time
from dataclasses import dataclass
from typing import Any, List, Optional
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
import pynvml
from pydantic import BaseModel, Field
import uvicorn
import traceback
import logging
import logging.handlers
import datetime
from mesh_decimation import decimate_mesh, transfer_labels

# Import AutoMask from the provided script
try:
    from auto_mask import AutoMask
except ImportError as e:
    print(f"Warning: Could not import AutoMask. Dependencies might be missing. Error: {e}")
    AutoMask = None

# ── Logging Setup ──────────────────────────────────────────────────────────────

class TaipeiFormatter(logging.Formatter):
    """Timestamps always in UTC+8 (Taiwan), independent of system timezone."""
    _tz = datetime.timezone(datetime.timedelta(hours=8))

    def formatTime(self, record, datefmt=None):
        dt = datetime.datetime.fromtimestamp(record.created, tz=self._tz)
        return dt.strftime(datefmt or "%Y-%m-%d %H:%M:%S")


class TaipeiAccessFormatter(logging.Formatter):
    """Format uvicorn.access records to match app log style.

    uvicorn passes (client_addr, method, full_path, http_version, status_code)
    as positional args on the LogRecord.  We parse them here so the output
    matches the app log timestamp/levelname layout.
    """
    _tz = datetime.timezone(datetime.timedelta(hours=8))

    def formatTime(self, record, datefmt=None):
        dt = datetime.datetime.fromtimestamp(record.created, tz=self._tz)
        return dt.strftime("%Y-%m-%d %H:%M:%S")

    def format(self, record):
        ts = self.formatTime(record)
        try:
            client_addr, method, full_path, http_version, status_code = record.args
            if isinstance(client_addr, tuple):
                client_addr = "%s:%s" % client_addr
            elif not client_addr:
                client_addr = "(unknown)"
            return (
                f'{ts} [ACCESS  ] {client_addr} - '
                f'"{method} {full_path} HTTP/{http_version}" {status_code}'
            )
        except Exception:
            return f"{ts} [ACCESS  ] {record.getMessage()}"


class HealthCheckFilter(logging.Filter):
    """Suppress uvicorn.access entries for GET /health (stops healthcheck log spam)."""
    def filter(self, record: logging.LogRecord) -> bool:
        return "GET /health" not in record.getMessage()


_LOG_DIR = "/app/logs"
os.makedirs(_LOG_DIR, exist_ok=True)
_log_fmt = TaipeiFormatter("%(asctime)s [%(levelname)-8s] %(message)s")


def _rotating(filename: str, fmt: logging.Formatter = None) -> logging.handlers.TimedRotatingFileHandler:
    h = logging.handlers.TimedRotatingFileHandler(
        os.path.join(_LOG_DIR, filename),
        when="midnight",
        backupCount=14,
        encoding="utf-8",
    )
    h.setFormatter(fmt if fmt is not None else _log_fmt)
    return h


def _reconfigure_uvicorn_access_logger() -> None:
    """Apply our formatter to uvicorn.access AFTER uvicorn's dictConfig has run.

    uvicorn calls logging.config.dictConfig() during startup, replacing any
    handlers set at import time.  This function must be called from the startup
    event handler so our formatter takes effect on the final handler list.
    """
    _access_fmt = TaipeiAccessFormatter()
    uv = logging.getLogger("uvicorn.access")
    uv.handlers.clear()
    uv.filters.clear()
    uv.propagate = False
    uv.addFilter(HealthCheckFilter())
    ch = logging.StreamHandler()
    ch.setFormatter(_access_fmt)
    uv.addHandler(ch)
    uv.addHandler(_rotating("access.log", _access_fmt))


# app logger — business logic, stdout + rotating file
logger = logging.getLogger("p3sam")
logger.setLevel(logging.DEBUG)
logger.propagate = False
_ch = logging.StreamHandler()
_ch.setFormatter(_log_fmt)
logger.addHandler(_ch)
logger.addHandler(_rotating("app.log"))

# uvicorn.error (server startup / shutdown messages) → file
# Note: uvicorn.access is configured in the startup event (see _reconfigure_uvicorn_access_logger)
logging.getLogger("uvicorn.error").addHandler(_rotating("uvicorn.log"))


def log_gpu_memory(label: str) -> None:
    if not torch.cuda.is_available():
        return
    alloc = torch.cuda.memory_allocated() / 1024**3
    rsvd  = torch.cuda.memory_reserved()  / 1024**3
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(_NVML_GPU_INDEX)
        info   = pynvml.nvmlDeviceGetMemoryInfo(handle)
        driver = info.used / 1024**3
    except Exception:
        driver = -1.0
    logger.info(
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
    """Return True if used VRAM on the physical GPU is below limit_gb. Fail-open on errors."""
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(_NVML_GPU_INDEX)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        used_gb = info.used / 1024 ** 3
        return used_gb < limit_gb
    except Exception:
        return True  # nvml unavailable — let the request through


# Physical GPU index for pynvml queries.
# pynvml ignores CUDA_VISIBLE_DEVICES and always addresses physical GPUs directly.
# Set NVML_GPU_INDEX to match the device_ids value in docker-compose.yml.
_NVML_GPU_INDEX = int(os.environ.get("NVML_GPU_INDEX", "1"))


def _get_vram_used_gb() -> Optional[float]:
    """Return driver-reported TOTAL VRAM usage on the physical GPU (all processes).

    Used for monitoring/observability only — do NOT use for unhealthy detection on
    shared GPUs, because it includes other containers' allocations.
    """
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(_NVML_GPU_INDEX)
        return pynvml.nvmlDeviceGetMemoryInfo(handle).used / 1024**3
    except Exception:
        return None


def _get_torch_vram_gb() -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Return (allocated_gb, reserved_gb, fragmentation_ratio) for THIS process.

    All values are per-process (PyTorch's view of this container's GPU allocations).
    fragmentation_ratio = (reserved - allocated) / reserved.  A high value while
    idle means the allocator has cached-but-fragmented blocks that may prevent large
    contiguous allocations — the classic sign of GPU memory fragmentation.
    """
    if not torch.cuda.is_available():
        return None, None, None
    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved  = torch.cuda.memory_reserved()  / 1024**3
    frag = (reserved - allocated) / reserved if reserved > 0 else 0.0
    return allocated, reserved, frag


# Per-process VRAM ceiling for leak detection.
# Uses torch.cuda.memory_reserved() (this container only), so it is safe for
# shared-GPU deployments — NOT affected by other containers' allocations.
# Tune for p3sam: model ≈ 20–30 GB; threshold should be well above that.
TORCH_VRAM_LEAK_LIMIT_GB = float(os.environ.get("TORCH_VRAM_LEAK_LIMIT_GB", "45.0"))

# Force-restart flag: set by the GPU worker on CUDA OOM (fragmentation or true OOM).
# /health returns 503 whenever this is True, which triggers autoheal restart.
_force_restart: bool = False
_force_restart_reason: str = ""


def _set_force_restart(reason: str) -> None:
    global _force_restart, _force_restart_reason
    _force_restart = True
    _force_restart_reason = reason
    logger.error(f"[ForceRestart] Flagged for autoheal restart: {reason}")

# --- Response Schemas ---

class HealthResponse(BaseModel):
    status: str
    model_available: bool = Field(description="AutoMask 是否成功 import（False 表示依賴未安裝）")
    gpu_busy: bool = Field(description="GPU Semaphore 是否鎖定中（是否有推論正在執行）")
    queue_size: int = Field(description="目前等待中的請求數量")
    queue_capacity: int = Field(description="Queue 最大容量（超過回 429）")
    active_jobs: int = Field(description="job store 中的 job 數量")

class SegmentResponse(BaseModel):
    segmented_glb: str = Field(description="分割結果 GLB 的下載路徑，傳入 GET /download/{request_id}/{file_name}")
    request_id: str = Field(description="此次請求的 UUID")
    num_parts: int = Field(description="偵測到的零件數量（face label >= 0 的唯一 ID 數）")
    texture_preserved: bool = Field(description="True=輸入有 UV texture 且已保留；False=以隨機顏色區分各 part")
    decimation_applied: bool = Field(default=False, description="True=mesh 面數超過 max_faces 自動降面")
    original_faces: int | None = Field(default=None, description="降面前的原始面數（未降面時為 null）")
    decimated_faces: int | None = Field(default=None, description="降面後的面數（未降面時為 null）")

app = FastAPI(title="P3-SAM 3D Segmentation API")

# CORS configuration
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

# Configuration
OUTPUT_DIR = tempfile.mkdtemp()
SUPPORTED_MESH_EXTENSIONS = {'.glb', '.ply', '.obj'}

# 注意：我們移除了全域變數 auto_mask_model，因為我们要每次請求都重新建立並銷毀

# ---------------------------------------------------------------------------
# Job store
# ---------------------------------------------------------------------------
@dataclass
class JobRecord:
    job_id: str
    status: str          # "queued" | stage name | "completed" | "failed"
    created_at: datetime.datetime
    result: Optional[Any] = None
    error: Optional[dict] = None
    output_dir: Optional[str] = None
    progress: Optional[dict[str, int]] = None  # {"current": N, "total": M} or None

_jobs: dict[str, JobRecord] = {}

# Jobs marked for cancellation (set before worker dequeues them)
_cancelled_jobs: set[str] = set()


# ---------------------------------------------------------------------------
# GPU request queue (single queue — P3SAM has one model)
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

        # Skip jobs that were cancelled while waiting in queue
        if job_id in _cancelled_jobs:
            _cancelled_jobs.discard(job_id)
            _infer_queue.task_done()
            continue

        async with _gpu_semaphore:
            _gpu_processing = True
            _jobs[job_id].status = "processing"
            try:
                result = await run_in_threadpool(sync_fn)
                _jobs[job_id].status = "completed"
                _jobs[job_id].result = result
            except Exception as exc:
                sc, error_code, message = classify_exception(exc)
                # OOM may indicate CUDA fragmentation — flag for autoheal restart.
                if error_code == "GPU_OOM":
                    _set_force_restart(
                        f"CUDA OOM during inference (job={job_id}): {exc} — "
                        "possible memory fragmentation; autoheal will restart this container"
                    )
                _jobs[job_id].status = "failed"
                _jobs[job_id].error = {"error_code": error_code, "message": message}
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
            logger.info(f"[TTL Cleanup] Removed {len(to_delete)} expired job(s)")

def set_seed(seed: int):
    """全局設定所有隨機種子，確保結果可重現"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def load_model_instance(
    point_num: int = 100000,
    prompt_num: int = 400,
    threshold: float = 0.95,
    post_process: bool = True,
):
    """
    每次呼叫時建立一個新的模型實例
    """
    if AutoMask is None:
        raise RuntimeError("AutoMask class not available.")

    ckpt_path = None # Set your checkpoint path here

    log_gpu_memory("before model load")
    logger.info(f"Loading P3SAM model (point_num={point_num}, prompt_num={prompt_num}, threshold={threshold}, post_process={post_process})...")
    model = AutoMask(
        ckpt_path=ckpt_path,
        point_num=point_num,
        prompt_num=prompt_num,
        threshold=threshold,
        post_process=post_process,
    )
    log_gpu_memory("model loaded")
    return model

def classify_exception(e: Exception) -> tuple[int, str, str]:
    """
    將例外分類為對應的 HTTP 狀態碼、錯誤代碼與說明。
    回傳 (status_code, error_code, human_readable_message)

    HTTP status code 語義：
      503 GPU_OOM           — GPU 記憶體不足，稍後可重試（附 Retry-After header）
      503 MODEL_UNAVAILABLE — 模型載入失敗或依賴不可用，稍後可重試
      507 DISK_FULL         — 磁碟空間不足，需人工介入
      500 INFERENCE_ERROR   — 未知推論錯誤，不可自動重試
    """
    if isinstance(e, torch.cuda.OutOfMemoryError):
        return 503, "GPU_OOM", "GPU out of memory. Free some VRAM and retry."
    if isinstance(e, RuntimeError) and "out of memory" in str(e).lower():
        return 503, "GPU_OOM", "GPU out of memory. Free some VRAM and retry."
    if isinstance(e, RuntimeError) and (
        "Model loading failed" in str(e) or "class not available" in str(e)
    ):
        return 503, "MODEL_UNAVAILABLE", str(e)
    if isinstance(e, OSError) and getattr(e, "errno", None) == 28:
        return 507, "DISK_FULL", "Server disk is full. Contact administrator."
    return 500, "INFERENCE_ERROR", str(e)

# Swagger 文件用的 responses 描述
GPU_ERROR_RESPONSES = {
    429: {
        "description": "Queue 已滿，請稍後重試",
        "content": {
            "application/json": {
                "example": {"detail": {"error_code": "QUEUE_FULL", "message": "Server busy, please retry later"}}
            }
        },
    },
    504: {
        "description": "推論逾時",
        "content": {
            "application/json": {
                "example": {"detail": {"error_code": "INFERENCE_TIMEOUT", "message": "Inference timed out"}}
            }
        },
    },
    503: {
        "description": "GPU OOM 或模型/依賴不可用，稍後可重試（含 `Retry-After: 30` header）",
        "content": {
            "application/json": {
                "examples": {
                    "GPU_OOM": {
                        "summary": "GPU out of memory",
                        "value": {"detail": {"error_code": "GPU_OOM", "message": "GPU out of memory. Free some VRAM and retry."}},
                    },
                    "MODEL_UNAVAILABLE": {
                        "summary": "AutoMask unavailable",
                        "value": {"detail": {"error_code": "MODEL_UNAVAILABLE", "message": "AutoMask class not available."}},
                    },
                }
            }
        },
    },
    507: {
        "description": "Server 磁碟空間不足，需人工介入",
        "content": {
            "application/json": {
                "example": {"detail": {"error_code": "DISK_FULL", "message": "Server disk is full. Contact administrator."}}
            }
        },
    },
    500: {
        "description": "未知推論錯誤，不可自動重試",
        "content": {
            "application/json": {
                "example": {"detail": {"error_code": "INFERENCE_ERROR", "message": "<exception message>"}}
            }
        },
    },
}

def release_model_memory(model):
    """強制釋放模型佔用的 CPU 和 GPU 記憶體。

    即使清理過程本身發生例外也不會向上拋出，確保 finally 區塊不會二次崩潰。
    """
    logger.info("Cleaning up GPU memory...")
    try:
        del model
        flush_gpu()
        logger.info("GPU memory released.")
    except Exception as cleanup_err:
        logger.warning(f"GPU memory cleanup failed (non-critical): {type(cleanup_err).__name__}: {cleanup_err}")

class _ModelCache:
    """Single-slot GPU cache for AutoMask instances.

    Cache key = (point_num, prompt_num, threshold, post_process).
    Evicts when a different key is requested or on any GPU error.

    Thread safety: guaranteed by _gpu_semaphore (Semaphore(1)).
    """

    def __init__(self) -> None:
        self._model = None
        self._key: tuple | None = None

    def get(self, key: tuple):
        """Return cached model if key matches, else None."""
        if self._key == key and self._model is not None:
            logger.info(f"[ModelCache] hit: {key}")
            return self._model
        return None

    def put(self, key: tuple, model) -> None:
        """Store a freshly loaded model. Call after a cache miss + load."""
        self._model = model
        self._key = key
        logger.info(f"[ModelCache] stored: {key}")

    def evict(self) -> None:
        """Release GPU memory for the cached model. No-op if empty."""
        if self._model is None:
            return
        logger.info(f"[ModelCache] evicting: {self._key}")
        release_model_memory(self._model)
        self._model = None
        self._key = None


_model_cache = _ModelCache()


@app.on_event("startup")
async def _start_gpu_worker():
    asyncio.create_task(_gpu_worker_loop())
    asyncio.create_task(_cleanup_loop())
    logger.info(f"GPU worker started (queue maxsize={QUEUE_MAX_SIZE})")
    # Must run AFTER uvicorn's dictConfig to take effect (see _reconfigure_uvicorn_access_logger)
    _reconfigure_uvicorn_access_logger()


@app.get("/health")
async def health_check():
    torch_alloc_gb, torch_rsvd_gb, frag_ratio = _get_torch_vram_gb()
    nvml_total_gb = _get_vram_used_gb()  # total GPU usage (all processes) — informational only

    # Per-process VRAM leak: torch-reserved exceeds expected ceiling while idle.
    # Using torch stats (not pynvml) makes this safe for shared-GPU deployments.
    torch_leaked = (
        torch_rsvd_gb is not None
        and torch_rsvd_gb > TORCH_VRAM_LEAK_LIMIT_GB
        and not _gpu_processing
    )
    body = {
        "model_available": AutoMask is not None,
        "gpu_busy": _gpu_processing,
        "queue_size": _infer_queue.qsize(),
        "queue_capacity": QUEUE_MAX_SIZE,
        "active_jobs": len(_jobs),
        # Per-process torch stats (this container only)
        "torch_allocated_gb": round(torch_alloc_gb, 2) if torch_alloc_gb is not None else None,
        "torch_reserved_gb":  round(torch_rsvd_gb,  2) if torch_rsvd_gb  is not None else None,
        "torch_vram_leak_limit_gb": TORCH_VRAM_LEAK_LIMIT_GB,
        "fragmentation_ratio": round(frag_ratio, 3) if frag_ratio is not None else None,
        # Total GPU VRAM from driver (all processes on this GPU — informational)
        "nvml_total_gpu_vram_gb": round(nvml_total_gb, 2) if nvml_total_gb is not None else None,
    }

    # Priority 1: force restart (CUDA OOM / fragmentation triggered during inference)
    if _force_restart:
        logger.error(f"[Health] Returning unhealthy (force_restart): {_force_restart_reason}")
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "reason": "force_restart_flagged",
                "force_restart_reason": _force_restart_reason,
                **body,
            },
        )

    # Priority 2: per-process VRAM leak detected while idle
    if torch_leaked:
        logger.warning(
            f"[Health] VRAM leak: torch_reserved={torch_rsvd_gb:.2f} GB "
            f"> {TORCH_VRAM_LEAK_LIMIT_GB} GB threshold"
        )
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "reason": "torch_vram_leak_detected", **body},
        )

    return {"status": "ok", **body}


@app.post("/segment", responses=GPU_ERROR_RESPONSES)
@_limiter.limit("15/minute")
async def segment_3d(
    request: Request,
    file: UploadFile = File(...),
    point_num: int = Form(100000, ge=1000, le=500000, description="點雲取樣數量，越大越精確但越慢"),
    prompt_num: int = Form(400, ge=10, le=1000, description="分割 Prompt 數量"),
    threshold: float = Form(0.95, ge=0.0, le=1.0, description="分割信心閾值"),
    post_process: bool = Form(True, description="是否套用後處理"),
    clean_mesh: bool = Form(True, description="推論前是否清理 Mesh"),
    seed: int = Form(42, description="隨機種子，控制點雲取樣與 Prompt 選取的可重現性"),
    prompt_bs: int = Form(32, ge=1, le=400, description="Prompt 推理 batch size，越大越快但佔用更多 VRAM"),
    max_faces: int = Form(100000, ge=10000, le=1000000, description="面數上限，超過自動降面再分割"),
):
    ext = os.path.splitext(file.filename or '')[1].lower()
    if ext not in SUPPORTED_MESH_EXTENSIONS:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported file type '{ext}'. Must be one of: {sorted(SUPPORTED_MESH_EXTENSIONS)}",
        )

    request_id = str(uuid.uuid4())
    job_dir = os.path.join(OUTPUT_DIR, request_id)
    os.makedirs(job_dir, exist_ok=True)

    input_filename = file.filename or "input.glb"
    input_path = os.path.join(job_dir, input_filename)
    output_glb_path = os.path.join(job_dir, "segmented_output_parts.glb")

    try:
        # 1. 儲存檔案 (no GPU — done outside the queue)
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # 2. 載入 Mesh，保留完整 visual（UV / texture）
        _loaded = trimesh.load(input_path, process=False)
        if isinstance(_loaded, trimesh.Scene):
            # Scene（多 submesh）→ 合併成單一 Trimesh，盡量保留 UV
            mesh = _loaded.dump(concatenate=True)
        else:
            mesh = _loaded

        # 偵測 UV texture
        has_texture = isinstance(mesh.visual, trimesh.visual.texture.TextureVisuals)

        # 有 texture 時強制 clean_mesh=False：
        # auto_mask.py:775 用 trimesh.Trimesh(vertices, faces) 重建 mesh 會丟掉 UV，
        # 必須跳過那個路徑才能在 inference 後還能做 submesh 分割並保留 UV。
        effective_clean_mesh = clean_mesh
        if has_texture and clean_mesh:
            effective_clean_mesh = False
            logger.info("Input mesh has UV texture — forcing clean_mesh=False to preserve UVs.")

        # ── Decimation (if needed) ───────────────────────────────────────
        decimation_applied = False
        original_faces_count = None
        decimated_faces_count = None
        inference_mesh = mesh  # default: run on original

        num_faces = mesh.faces.shape[0]
        if num_faces > max_faces:
            logger.info(f"Mesh has {num_faces} faces (> {max_faces}), decimating...")
            try:
                inference_mesh = decimate_mesh(mesh, max_faces)
                decimation_applied = True
                original_faces_count = num_faces
                decimated_faces_count = inference_mesh.faces.shape[0]
            except Exception as dec_err:
                logger.warning(
                    f"Decimation failed ({type(dec_err).__name__}: {dec_err}), "
                    f"falling back to original mesh."
                )
                inference_mesh = mesh

        # When decimation is applied, cleaning would change face order
        # and break the centroid-based label transfer mapping.
        if decimation_applied:
            effective_clean_mesh = False

        # 3. Build sync function: GPU inference + GLB export (runs inside threadpool).
        #    Everything that depends on face_ids / export_mesh is consolidated here
        #    so the job result is the complete response dict.
        class _SegmentingMonitor:
            """Thread-safe stdout/stderr monitor that parses "漏掉mask: XX%" tqdm lines.

            Captures both sys.stdout and sys.stderr into a shared StringIO buffer,
            then a background thread reads and regex-matches progress lines to update
            job progress in _jobs.

            tqdm writes to stderr by default — we intercept both streams so that
            progress tracking works in any non-interactive (e.g. container) environment.
            """
            _RE = re.compile(r"漏掉mask:\s+(\d+)%")

            class _BothStream:
                """Writable stream that writes to a StringIO buffer and optionally
                to the original stdout/stderr (for logging actual output).

                Set `pass_through` to False to suppress all output (silent mode).
                """
                def __init__(self, buf, real_stream, lock, pass_through=False):
                    self._buf = buf
                    self._real = real_stream
                    self._lock = lock
                    self._pass_through = pass_through

                def write(self, data):
                    with self._lock:
                        self._buf.write(data)
                    if self._pass_through:
                        self._real.write(data)
                    return len(data)

                def flush(self):
                    with self._lock:
                        self._buf.flush()
                    if self._pass_through:
                        self._real.flush()

                def isatty(self):
                    return False  # ensures tqdm knows it's not a real TTY and still outputs

                @property
                def encoding(self):
                    return getattr(self._real, "encoding", "utf-8")

            def __init__(self, total: int):
                self._lock = threading.Lock()
                self._buf = io.StringIO()
                self._thread: threading.Thread | None = None
                self._stop = threading.Event()
                self._total = total
                self._old_stdout = None
                self._old_stderr = None

            def _read_loop(self, job_id: str):
                pos = 0
                while not self._stop.is_set():
                    time.sleep(0.1)
                    with self._lock:
                        self._buf.seek(pos)
                        chunk = self._buf.read()
                        pos += len(chunk)
                        for line in chunk.splitlines():
                            m = self._RE.search(line)
                            if m:
                                pct = int(m.group(1))
                                # tqdm prints 0%..100%, map to current prompt index
                                current = int(round(pct / 100.0 * self._total))
                                _jobs[job_id].progress = {"current": current, "total": self._total}

            def __enter__(self):
                self._old_stdout = sys.stdout
                self._old_stderr = sys.stderr
                sys.stdout = self._BothStream(self._buf, self._old_stdout, self._lock, pass_through=False)
                sys.stderr = self._BothStream(self._buf, self._old_stderr, self._lock, pass_through=False)
                self._thread = threading.Thread(target=self._read_loop, args=(request_id,), daemon=True)
                self._thread.start()
                return self

            def __exit__(self, *args):
                self._stop.set()
                if self._thread:
                    self._thread.join(timeout=2)
                sys.stdout = self._old_stdout
                sys.stderr = self._old_stderr

        def run_inference_sync():
            _jobs[request_id].status = "segmenting"
            cache_key = (point_num, prompt_num, threshold, post_process)
            try:
                _model = _model_cache.get(cache_key)
                if _model is None:
                    _model_cache.evict()
                    _model = load_model_instance(
                        point_num=point_num,
                        prompt_num=prompt_num,
                        threshold=threshold,
                        post_process=post_process,
                    )
                    _model_cache.put(cache_key, _model)

                model_vram_gb = torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()

                set_seed(seed)
                logger.info("P3SAM model start segmentation.")
                with _SegmentingMonitor(prompt_num):
                    _aabb, _face_ids, _final_mesh = _model.predict_aabb(
                        inference_mesh,
                        save_path=job_dir,
                        save_mid_res=False,
                        show_info=True,
                        clean_mesh_flag=effective_clean_mesh,
                        seed=seed,
                        prompt_bs=prompt_bs,
                        is_parallel=False,
                    )
                logger.info("Segmentation done.")

                if torch.cuda.is_available():
                    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
                    curr_gb = torch.cuda.memory_allocated() / 1024**3
                    logger.info(
                        f"GPU memory [segmentation done]: "
                        f"model_weights={model_vram_gb:.2f} GB  "
                        f"inference_peak={peak_gb:.2f} GB  "
                        f"inference_overhead={peak_gb - model_vram_gb:.2f} GB  "
                        f"current_after={curr_gb:.2f} GB"
                    )

                if decimation_applied:
                    _face_ids = transfer_labels(mesh, inference_mesh, _face_ids)
                    export_mesh = mesh
                else:
                    export_mesh = _final_mesh

                # GLB export (CPU work, consolidated here so result dict is complete)
                _jobs[request_id].status = "exporting"
                unique_ids = np.unique(_face_ids)
                part_ids = [int(uid) for uid in unique_ids if uid >= 0]
                num_parts = len(part_ids)

                if has_texture:
                    scene = trimesh.Scene()
                    for part_id in part_ids:
                        face_mask = np.where(_face_ids == part_id)[0]
                        sub = export_mesh.submesh([face_mask], append=True)
                        scene.add_geometry(sub, node_name=f"part_{part_id}")
                    scene.export(output_glb_path)
                    logger.info(f"Exported {num_parts} textured parts (UV preserved).")
                else:
                    rng = np.random.default_rng(seed)
                    color_map = {
                        uid: rng.integers(30, 230, size=3, dtype=np.uint8)
                        for uid in part_ids
                    }
                    face_colors = np.array(
                        [color_map[fid] if fid >= 0 else [64, 64, 64] for fid in _face_ids],
                        dtype=np.uint8,
                    )
                    mesh_out = export_mesh.copy()
                    mesh_out.visual.face_colors = face_colors
                    mesh_out.export(output_glb_path)
                    logger.info(f"Exported {num_parts} color-coded parts (no texture).")

                flush_gpu()
                _jobs[request_id].progress = None
                return {
                    "segmented_glb": f"/download/{request_id}/segmented_output_parts.glb",
                    "request_id": request_id,
                    "num_parts": num_parts,
                    "texture_preserved": has_texture,
                    "decimation_applied": decimation_applied,
                    "original_faces": original_faces_count,
                    "decimated_faces": decimated_faces_count,
                }

            except Exception:
                _model_cache.evict()
                raise

        _jobs[request_id] = JobRecord(
            job_id=request_id,
            status="loading",
            created_at=datetime.datetime.now(),
            output_dir=job_dir,
        )
        try:
            queue_pos = await _submit_to_gpu_worker(run_inference_sync, request_id, job_dir)
        except HTTPException:
            _jobs.pop(request_id, None)
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        logger.info(f"[Segment] id={request_id} queued at position {queue_pos}")
        return {"job_id": request_id, "status": "queued", "queue_position": queue_pos}

    except HTTPException:
        raise
    except Exception as e:
        status, error_code, message = classify_exception(e)
        logger.error(f"[{error_code}] request_id={request_id} | {type(e).__name__}: {e}")
        traceback.print_exc()
        headers = {"Retry-After": "30"} if status == 503 else {}
        raise HTTPException(
            status_code=status,
            detail={"error_code": error_code, "message": message},
            headers=headers,
        )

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
        "progress": job.progress,
        "result": job.result,
        "error": job.error,
    }


_CANCEL_ERROR_RESPONSES = {
    404: {"description": "JOB_NOT_FOUND — job_id is unknown or has already expired"},
    409: {"description": "JOB_NOT_CANCELLABLE — job is already processing, completed, or failed"},
}


@app.delete("/jobs/{job_id}", responses=_CANCEL_ERROR_RESPONSES)
async def cancel_job(job_id: str):
    """Cancel a queued job before it enters the GPU worker.

    Returns 404 if the job is unknown or expired.
    Returns 409 if the job is already processing / completed / failed.
    """
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(
            status_code=404,
            detail={"error_code": "JOB_NOT_FOUND", "message": f"Job {job_id} not found or expired"},
        )
    if job.status != "queued":
        raise HTTPException(
            status_code=409,
            detail={
                "error_code": "JOB_NOT_CANCELLABLE",
                "message": f"Job is in '{job.status}' state and cannot be cancelled",
            },
        )
    _cancelled_jobs.add(job_id)
    job.status = "failed"
    job.error = {"error_code": "CANCELLED", "message": "Job was cancelled by user"}
    if job.output_dir:
        shutil.rmtree(job.output_dir, ignore_errors=True)
        job.output_dir = None
    logger.info(f"[Cancel] job_id={job_id} cancelled by user request")
    return {"job_id": job_id, "status": "cancelled"}


@app.get("/download/{request_id}/{file_name}")
@_limiter.limit("120/minute")
async def download_file(request: Request, request_id: str, file_name: str):
    file_path = os.path.join(OUTPUT_DIR, request_id, file_name)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(file_path, media_type='application/octet-stream', filename=file_name)

@app.on_event("shutdown")
async def cleanup():
    shutil.rmtree(OUTPUT_DIR, ignore_errors=True)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5001)
