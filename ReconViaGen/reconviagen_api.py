import io
import os
import sys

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
import threading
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
    """Timestamps always in UTC+8 (Taiwan), independent of system timezone."""
    _TZ = datetime.timezone(datetime.timedelta(hours=8))

    def formatTime(self, record, datefmt=None):
        dt = datetime.datetime.fromtimestamp(record.created, tz=self._TZ)
        return dt.strftime(datefmt or "%Y-%m-%d %H:%M:%S")


class TaiwanAccessFormatter(logging.Formatter):
    """Format uvicorn.access records to match app log style.

    uvicorn passes (client_addr, method, full_path, http_version, status_code)
    as positional args on the LogRecord.  We parse them here so the output
    matches the app log timestamp/levelname layout.
    """
    _TZ = datetime.timezone(datetime.timedelta(hours=8))

    def formatTime(self, record, datefmt=None):
        dt = datetime.datetime.fromtimestamp(record.created, tz=self._TZ)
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


def _reconfigure_uvicorn_access_logger() -> None:
    """Apply our formatter to uvicorn.access AFTER uvicorn's dictConfig has run.

    uvicorn calls logging.config.dictConfig() during startup, replacing any
    handlers set at import time.  This function must be called from the startup
    event handler so our formatter takes effect on the final handler list.
    """
    _access_fmt = TaiwanAccessFormatter()
    uv = logging.getLogger("uvicorn.access")
    uv.handlers.clear()
    uv.filters.clear()
    uv.propagate = False
    uv.addFilter(HealthCheckFilter())
    ch = logging.StreamHandler()
    ch.setFormatter(_access_fmt)
    uv.addHandler(ch)
    uv.addHandler(_rotating_file_handler("access.log", _access_fmt))


# Formatters
_fmt = TaiwanFormatter("%(asctime)s [%(levelname)-8s] %(message)s")

# app logger — business logic, stdout + rotating file
app_logger = logging.getLogger("app")
app_logger.setLevel(logging.DEBUG)
app_logger.propagate = False
_ch = logging.StreamHandler()
_ch.setFormatter(_fmt)
app_logger.addHandler(_ch)
app_logger.addHandler(_rotating_file_handler("app.log", _fmt))

# uvicorn.error (server startup / shutdown messages) → file
# Note: uvicorn.access is configured in the startup event (see _reconfigure_uvicorn_access_logger)
logging.getLogger("uvicorn").addHandler(_rotating_file_handler("uvicorn.log", _fmt))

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
            except torch.cuda.OutOfMemoryError as oom:
                # OOM may indicate CUDA fragmentation — flag for autoheal restart.
                _set_force_restart(
                    f"CUDA OOM during inference (job={job_id}): {oom} — "
                    "possible memory fragmentation; autoheal will restart this container"
                )
                _jobs[job_id].status = "failed"
                _jobs[job_id].error = {"error_code": "GPU_OOM", "message": str(oom)}
            except Exception as exc:
                error_msg = str(exc)
                if "out of memory" in error_msg.lower():
                    _set_force_restart(
                        f"RuntimeError OOM during inference (job={job_id}): {error_msg}"
                    )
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
        handle = pynvml.nvmlDeviceGetHandleByIndex(_NVML_GPU_INDEX)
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
# Tune for reconviagen: model ≈ 45–55 GB; threshold should be well above that.
TORCH_VRAM_LEAK_LIMIT_GB = float(os.environ.get("TORCH_VRAM_LEAK_LIMIT_GB", "80.0"))

# Force-restart flag: set by the GPU worker on CUDA OOM (fragmentation or true OOM).
# /health returns 503 whenever this is True, which triggers autoheal restart.
_force_restart: bool = False
_force_restart_reason: str = ""


def _set_force_restart(reason: str) -> None:
    global _force_restart, _force_restart_reason
    _force_restart = True
    _force_restart_reason = reason
    app_logger.error(f"[ForceRestart] Flagged for autoheal restart: {reason}")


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
    # Must run AFTER uvicorn's dictConfig to take effect (see _reconfigure_uvicorn_access_logger)
    _reconfigure_uvicorn_access_logger()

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
        "model_loaded": pipeline is not None,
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
        app_logger.error(f"[Health] Returning unhealthy (force_restart): {_force_restart_reason}")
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
        app_logger.warning(
            f"[Health] VRAM leak: torch_reserved={torch_rsvd_gb:.2f} GB "
            f"> {TORCH_VRAM_LEAK_LIMIT_GB} GB threshold"
        )
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "reason": "torch_vram_leak_detected", **body},
        )

    return {"status": "ok", **body}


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

    class _TqdmMonitor:
        """Thread-safe stdout/stderr monitor that parses tqdm progress lines.

        Captures both sys.stdout and sys.stderr into a shared StringIO buffer,
        then a background thread reads and regex-matches "Sampling:  XX/XX" lines
        to update job progress in _jobs.

        tqdm writes to stderr by default — we intercept both streams so that
        progress tracking works in any non-interactive (e.g. container) environment.
        """
        import re as _re
        _SAMPLING_RE = _re.compile(r"Sampling:\s+(\d+)/(\d+)")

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

        def __init__(self):
            self._lock = threading.Lock()
            self._buf = io.StringIO()
            self._thread: threading.Thread | None = None
            self._stop = threading.Event()
            self._ss_total = ss_sampling_steps
            self._slat_total = slat_sampling_steps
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
                        m = self._SAMPLING_RE.search(line)
                        if m:
                            step = int(m.group(1))
                            total = int(m.group(2))
                            # SS sampler: progress 0 → ss_total; SLAT: ss_total → ss_total+slat_total
                            if total == self._ss_total:
                                # First sampler
                                current = step
                            else:
                                # Second sampler — accumulate
                                current = self._ss_total + step
                            total_steps = self._ss_total + self._slat_total
                            _jobs[job_id].progress = {"current": current, "total": total_steps}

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

        _jobs[request_id].status = "preprocessing"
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
        _jobs[request_id].status = "generating"
        with _TqdmMonitor():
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

        _jobs[request_id].status = "rendering"
        video_gs = render_utils.render_video(outputs['gaussian'][0], num_frames=120)['color']
        video_gs_path = os.path.join(output_dir, "gs.mp4")
        imageio.mimsave(video_gs_path, video_gs, fps=15)

        video_mesh = render_utils.render_video(outputs['mesh'][0], num_frames=120)['normal']
        video_mesh_path = os.path.join(output_dir, "mesh.mp4")
        imageio.mimsave(video_mesh_path, video_mesh, fps=15)

        video_rf_path = os.path.join(output_dir, "rf.mp4")
        shutil.copy(video_gs_path, video_rf_path)

        _jobs[request_id].status = "exporting"
        gs = outputs['gaussian'][0]
        mesh = outputs['mesh'][0]
        glb = postprocessing_utils.to_glb(gs, mesh, simplify=simplify, texture_size=texture_size, verbose=False)
        glb_path = os.path.join(output_dir, "output.glb")
        glb.export(glb_path)

        ply_path = os.path.join(output_dir, "output.ply")
        gs.save_ply(ply_path)

        _jobs[request_id].progress = None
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
        global _jobs
        batch_results = []
        total = len(items)
        app_logger.info(f"[Batch Start] job={batch_request_id} count={total}")
        for i, (item_id, item_dir, image, original_filename) in enumerate(items):
            # Create JobRecord for this item (required by _build_pipeline_sync)
            _jobs[item_id] = JobRecord(
                job_id=item_id,
                status="queued",
                created_at=datetime.datetime.now(),
                output_dir=item_dir,
            )
            # Update batch job progress to reflect current item being processed
            _jobs[batch_request_id].progress = {"current": i + 1, "total": total}
            app_logger.info(f"  Processing [{i+1}/{total}]: {original_filename}")
            try:
                sync_fn = _build_pipeline_sync(
                    images=[image], request_id=item_id, output_dir=item_dir,
                    seed=seed, simplify=simplify, texture_size=texture_size,
                    ss_guidance_strength=ss_guidance_strength, ss_sampling_steps=ss_sampling_steps,
                    slat_guidance_strength=slat_guidance_strength, slat_sampling_steps=slat_sampling_steps,
                    multiimage_algo="stochastic",
                )
                result = sync_fn()
                # Wrap result to match Qwen API format
                batch_results.append({
                    "status": "success",
                    "request_id": item_id,
                    "original_filename": original_filename,
                    "urls": {
                        "gaussian_video": result.get("gaussian_video"),
                        "radiance_video": result.get("radiance_video"),
                        "mesh_video": result.get("mesh_video"),
                        "glb_file": result.get("glb_file"),
                        "ply_file": result.get("ply_file"),
                    },
                })
            except Exception as e:
                app_logger.error(f"  [{original_filename}] failed: {e}")
                batch_results.append({
                    "status": "failed",
                    "request_id": item_id,
                    "original_filename": original_filename,
                    "error": str(e),
                })
        succeeded = sum(1 for r in batch_results if r.get("status") == "success")
        app_logger.info(f"[Batch End] job={batch_request_id} succeeded={succeeded}/{total}")
        # Clear progress on completion
        _jobs[batch_request_id].progress = None
        return {
            "total_count": total,
            "succeeded": succeeded,
            "failed": total - succeeded,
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
        "progress": job.progress,
        "result": job.result,
        "error": job.error,
    }


# =============================================================================
# Jobs: cancel endpoint
# =============================================================================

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
    app_logger.info(f"[Cancel] job_id={job_id} cancelled by user request")
    return {"job_id": job_id, "status": "cancelled"}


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
