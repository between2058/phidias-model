import asyncio
import datetime
import gc
import io
import logging
import logging.handlers
import os
import re
import sys
import threading
import time

# Must be set before importing torch — switches CUDA allocator to expandable
# segments (VMM-backed), which allows much finer-grained memory return to the
# driver after empty_cache().  Without this, PyTorch holds large fixed-size
# pool blocks that cannot be partially released, causing the ~38 GB gap
# between torch.cuda.memory_allocated() and nvidia-smi.
os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "expandable_segments:True,max_split_size_mb:512",
)

import pynvml
import random
import shutil
import time
import torch
import tempfile
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional
from PIL import Image

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

# --- Diffusers Imports ---
from diffusers import QwenImagePipeline, QwenImageEditPlusPipeline


# =============================================================================
# Logging Setup
# =============================================================================
LOG_DIR = "/app/logs"
os.makedirs(LOG_DIR, exist_ok=True)

_TZ_TAIPEI = datetime.timezone(datetime.timedelta(hours=8))


class _TaipeiFormatter(logging.Formatter):
    """Timestamps always in UTC+8 (Taiwan), independent of system timezone."""
    def formatTime(self, record, datefmt=None):
        dt = datetime.datetime.fromtimestamp(record.created, tz=_TZ_TAIPEI)
        return dt.strftime(datefmt or "%Y-%m-%d %H:%M:%S")


class _TaipeiAccessFormatter(logging.Formatter):
    """Format uvicorn.access records to match app log style.

    uvicorn passes (client_addr, method, full_path, http_version, status_code)
    as positional args on the LogRecord.  We parse them here so the output
    matches the app log timestamp/levelname layout.
    """
    def formatTime(self, record, datefmt=None):
        dt = datetime.datetime.fromtimestamp(record.created, tz=_TZ_TAIPEI)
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


class _HealthCheckFilter(logging.Filter):
    """Suppress uvicorn.access entries for GET /health (stops healthcheck log spam)."""
    def filter(self, record: logging.LogRecord) -> bool:
        return "GET /health" not in record.getMessage()


_log_fmt = _TaipeiFormatter("%(asctime)s [%(levelname)-8s] %(message)s")


def _make_rotating_handler(filename: str, fmt: logging.Formatter = None) -> logging.Handler:
    h = logging.handlers.TimedRotatingFileHandler(
        os.path.join(LOG_DIR, filename),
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
    uv = logging.getLogger("uvicorn.access")
    uv.handlers.clear()
    uv.filters.clear()
    uv.propagate = False
    uv.addFilter(_HealthCheckFilter())
    _access_fmt = _TaipeiAccessFormatter()
    ch = logging.StreamHandler()
    ch.setFormatter(_access_fmt)
    uv.addHandler(ch)
    uv.addHandler(_make_rotating_handler("access.log", _access_fmt))


# App logger — console + rotating file
logger = logging.getLogger("qwen_api")
logger.setLevel(logging.DEBUG)
_console_handler = logging.StreamHandler()
_console_handler.setFormatter(_log_fmt)
logger.addHandler(_console_handler)
logger.addHandler(_make_rotating_handler("app.log"))
logger.propagate = False

# uvicorn.error (server startup / shutdown messages) → file
# Note: uvicorn.access is configured in the startup event (see _reconfigure_uvicorn_access_logger)
logging.getLogger("uvicorn").addHandler(_make_rotating_handler("uvicorn.log"))


# --- Response Schemas ---

class HealthResponse(BaseModel):
    status: str
    device: str = Field(description="'cuda' 或 'cpu'")
    gpu_busy: bool = Field(description="GPU Semaphore 是否鎖定中（是否有推論正在執行）")
    queues: dict = Field(description="各 model queue 的 size / capacity")
    active_jobs: int = Field(description="job store 中的 job 數量")


class JobSubmitResponse(BaseModel):
    job_id: str
    status: str = Field(description="Always 'queued' on successful submit")
    queue_position: int = Field(description="1-based position in the model's queue")

class Text2ImgResponse(BaseModel):
    status: str
    request_id: str
    urls: List[str] = Field(description="生成圖片的下載路徑列表，與 seeds 一一對應")
    seeds: List[int] = Field(description="每張圖片實際使用的 RNG seed，與 urls 一一對應")

class EditResponse(BaseModel):
    status: str
    request_id: str
    input_url: str = Field(description="上傳的原始圖片下載路徑")
    result_urls: List[str] = Field(description="編輯結果圖片路徑列表，與 seeds 一一對應")
    seeds: List[int] = Field(description="每張結果使用的 RNG seed，與 result_urls 一一對應")

class EditMultiResponse(BaseModel):
    status: str
    request_id: str
    count: int = Field(description="上傳的圖片數量")
    inputs: List[str] = Field(description="上傳的原始圖片路徑列表")
    results: List[str] = Field(description="編輯結果路徑列表（目前固定為一張拼接大圖，故 len=1）")

class AngleResponse(BaseModel):
    status: str
    request_id: str
    input_url: str = Field(description="上傳的原始圖片下載路徑")
    results: Dict[str, str] = Field(
        description=(
            "生成的視角圖片 URL map。"
            "mode=custom 時 key 為 'custom'；"
            "mode=multi 時 key 為 'right', 'back', 'left'"
        )
    )

# --- 1. 初始化設定 ---
app = FastAPI(title="Qwen All-in-One API (Text2Img, Edit, Angle)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Per-IP rate limiting (slowapi)
#
# Inference endpoints  : 15/minute  — tight, each request consumes GPU minutes
# Download endpoints   : 120/minute — loose, just file serving
# Health               : unlimited  — monitoring probes must never be blocked
# ---------------------------------------------------------------------------
_limiter = Limiter(key_func=get_remote_address, default_limits=[])
app.state.limiter = _limiter
app.add_middleware(SlowAPIMiddleware)


async def _rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    """Return the same error envelope shape used by the rest of the API."""
    return JSONResponse(
        status_code=429,
        content={"detail": {"error_code": "RATE_LIMITED", "message": f"Rate limit exceeded: {exc.detail}"}},
        headers={"Retry-After": "60"},
    )


app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# 建立暫存目錄
OUTPUT_DIR = tempfile.mkdtemp()
logger.info(f"Output directory: {OUTPUT_DIR}")
logger.info(f"Log directory: {LOG_DIR}")

# 硬體設定
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32
MAX_SEED = 2147483647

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
# Sticky multi-queue dispatcher
#
# Three independent FIFO queues — one per model variant.  The sticky
# dispatcher avoids unnecessary model switches while preventing starvation.
#
# Queue items: (request_id, sync_fn, enqueue_monotonic_time)
# ---------------------------------------------------------------------------
QUEUE_MAX_SIZE: int = int(os.environ.get("QUEUE_MAX_SIZE", "3"))

QUEUE_CONFIGS: dict[str, dict] = {
    "text2img": {"max_wait_s": 180},
    "edit":     {"max_wait_s": 120},
    "angle":    {"max_wait_s":  45},
}
IDLE_GRACE_S = 3.0  # seconds to wait on an empty queue before switching

_queues: dict[str, asyncio.Queue] = {
    name: asyncio.Queue(maxsize=QUEUE_MAX_SIZE) for name in QUEUE_CONFIGS
}
_gpu_semaphore = asyncio.Semaphore(1)
_gpu_processing: bool = False


def _pick_next_queue(non_empty: dict[str, asyncio.Queue], _current: str | None) -> str:
    """Return the name of the queue whose oldest waiting job has been waiting longest."""
    oldest_enqueue = float("inf")
    chosen = next(iter(non_empty))
    for name, q in non_empty.items():
        items = list(q._queue)
        if items:
            enqueue_time = items[0][2]
            if enqueue_time < oldest_enqueue:
                oldest_enqueue = enqueue_time
                chosen = name
    return chosen


async def _sticky_dispatcher_loop() -> None:
    """Single GPU worker that sticks to one model queue while work is available."""
    global _gpu_processing
    current_queue_name: str | None = None
    last_job_time: float | None = None

    while True:
        non_empty = {name: q for name, q in _queues.items() if not q.empty()}

        if not non_empty:
            await asyncio.sleep(0.05)
            continue

        # ── Queue selection ──────────────────────────────────────────────
        if current_queue_name is None or _queues[current_queue_name].empty():
            idle_secs = (time.monotonic() - last_job_time) if last_job_time else 0
            should_switch = current_queue_name is None or (
                _queues[current_queue_name].empty() and idle_secs >= IDLE_GRACE_S
            )
            if should_switch:
                current_queue_name = _pick_next_queue(non_empty, current_queue_name)

        # ── Starvation protection ────────────────────────────────────────
        for name, q in non_empty.items():
            if name == current_queue_name or q.empty():
                continue
            items = list(q._queue)
            if items:
                oldest_wait = time.monotonic() - items[0][2]
                if oldest_wait > QUEUE_CONFIGS[name]["max_wait_s"]:
                    current_queue_name = name
                    break

        # ── Dequeue ──────────────────────────────────────────────────────
        try:
            request_id, sync_fn, _ = _queues[current_queue_name].get_nowait()
        except asyncio.QueueEmpty:
            await asyncio.sleep(0.05)
            continue

        # Skip jobs that were cancelled while waiting in queue
        if request_id in _cancelled_jobs:
            _cancelled_jobs.discard(request_id)
            continue

        last_job_time = time.monotonic()

        # ── Execute ──────────────────────────────────────────────────────
        async with _gpu_semaphore:
            _gpu_processing = True
            # Stage is set to specific name by the sync function; "processing"
            # is kept as the initial placeholder so the field is never empty.
            _jobs[request_id].status = "processing"
            try:
                result = await run_in_threadpool(sync_fn)
                _jobs[request_id].status = "completed"
                _jobs[request_id].result = result
            except Exception as exc:
                _, error_code, message = classify_exception(exc)
                # OOM may indicate CUDA fragmentation — flag for autoheal restart.
                if error_code == "GPU_OOM":
                    _set_force_restart(
                        f"CUDA OOM during {current_queue_name} inference — "
                        "possible memory fragmentation; autoheal will restart this container"
                    )
                _jobs[request_id].status = "failed"
                _jobs[request_id].error = {"error_code": error_code, "message": message}
            finally:
                _gpu_processing = False


async def _submit_to_gpu_worker(
    sync_fn: Any, queue_name: str, request_id: str, req_dir: str
) -> int:
    """Enqueue an inference job and return its 1-based queue position.

    Raises HTTPException(429) if the named queue is full.
    Creates a JobRecord in _jobs with status='queued'.
    """
    q = _queues[queue_name]
    if q.full():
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
    await q.put((request_id, sync_fn, time.monotonic()))
    return q.qsize()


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


# --- 2. 輔助函式與資料結構 ---

def log_gpu_memory(label: str):
    """記錄目前 GPU 記憶體用量。

    torch_alloc  = PyTorch tensor 實際佔用
    torch_rsvd   = PyTorch allocator 向 driver 保留的總量（含 free block cache）
    driver_used  = driver-level 實際佔用，與 nvidia-smi 一致，才是真實數字
    """
    if DEVICE != "cuda":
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

def flush_gpu():
    """強制清理 GPU 記憶體，包含 cuBLAS/cuDNN workspace。

    empty_cache() 只能歸還 PyTorch allocator 的 free block cache。
    _cuda_clearCublasWorkspaces() 才能清掉 cuBLAS 自己向 driver 申請的
    workspace，這是多次 inference 後 nvidia-smi 持續攀高的主因。
    """
    gc.collect()
    gc.collect()  # second pass handles circular references
    if not torch.cuda.is_available():
        return
    torch.cuda.synchronize()
    try:
        torch._C._cuda_clearCublasWorkspaces()
    except Exception:
        pass
    torch.cuda.empty_cache()
    # Second pass: clearCublasWorkspaces frees blocks back to PyTorch allocator;
    # a second empty_cache() returns those blocks to the driver.
    torch.cuda.empty_cache()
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
_NVML_GPU_INDEX = int(os.environ.get("NVML_GPU_INDEX", "0"))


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
# shared-GPU deployments — it is NOT affected by other containers' allocations.
# Tune per-service: qwen model ≈ 20–30 GB; leak threshold should be well above that.
TORCH_VRAM_FRAG_LIMIT_GB = float(os.environ.get("TORCH_VRAM_FRAG_LIMIT_GB", "30.0"))

# Force-restart flag: set by the GPU worker on CUDA OOM (fragmentation or true OOM).
# /health returns 503 whenever this is True, which triggers autoheal restart.
# Cleared automatically by container restart (process-level flag).
_force_restart: bool = False
_force_restart_reason: str = ""


def _set_force_restart(reason: str) -> None:
    global _force_restart, _force_restart_reason
    _force_restart = True
    _force_restart_reason = reason
    logger.error(f"[ForceRestart] Flagged for autoheal restart: {reason}")


class _ModelCache:
    """Single-slot GPU model cache.

    Keeps the most recently used pipeline loaded in VRAM.
    Evicts (CPU-offload + delete) the current pipeline when a different key
    is requested.

    Thread safety: guaranteed by _gpu_semaphore (Semaphore(1)) — only one
    thread ever calls these methods at a time.
    """

    def __init__(self) -> None:
        self._pipe = None
        self._key: Optional[str] = None

    def get(self, key: str):
        """Return the loaded pipeline if key matches, else None."""
        if self._key == key and self._pipe is not None:
            logger.info(f"[ModelCache] hit: {key}")
            return self._pipe
        return None

    def put(self, key: str, pipe) -> None:
        """Store a freshly loaded pipeline. Call after a cache miss + load."""
        self._pipe = pipe
        self._key = key
        logger.info(f"[ModelCache] stored: {key}")

    def evict(self) -> None:
        """CPU-offload and delete the cached pipeline, then flush VRAM.

        No-op if cache is already empty.
        """
        if self._pipe is None:
            return
        logger.info(f"[ModelCache] evicting: {self._key}")
        try:
            self._pipe.to("cpu")
        except Exception as exc:
            logger.warning(f"[ModelCache] pipe.to('cpu') failed during evict: {exc}")
        del self._pipe
        self._pipe = None
        self._key = None
        flush_gpu()


class _DiffusersTqdmMonitor:
    """Thread-safe stdout/stderr monitor that parses diffusers tqdm progress lines.

    Captures both sys.stdout and sys.stderr into a shared StringIO buffer,
    then a background thread reads and regex-matches "N/M" progress lines
    to update job progress in _jobs.

    tqdm writes to stderr by default — we intercept both streams so that
    progress tracking works in any non-interactive (e.g. container) environment.

    Diffusers tqdm formats look like:
      50%|█████████████| 25/50 [00:12<00:51,  1.08s/it]
    where the first number is the current step (1-based in display, 0-based in code).
    """
    _STEP_RE = re.compile(r"\s(\d+)/(\d+)\s+\[")

    def __init__(self, job_id: str):
        self._job_id = job_id
        self._lock = threading.Lock()
        self._buf = io.StringIO()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._old_stdout: Any = None
        self._old_stderr: Any = None

    class _BothStream:
        """Writable stream that writes to a StringIO buffer and optionally
        to the original stdout/stderr (for logging actual output).

        Set `pass_through` to False to suppress all output (silent mode).
        """
        def __init__(self, buf: io.StringIO, real_stream: Any, lock: threading.Lock,
                     pass_through: bool = False):
            self._buf = buf
            self._real = real_stream
            self._lock = lock
            self._pass_through = pass_through

        def write(self, data: str) -> int:
            with self._lock:
                self._buf.write(data)
            if self._pass_through:
                self._real.write(data)
            return len(data)

        def flush(self) -> None:
            with self._lock:
                self._buf.flush()
            if self._pass_through:
                self._real.flush()

        def isatty(self) -> bool:
            return False  # ensures tqdm knows it's not a real TTY and still outputs

        @property
        def encoding(self) -> str:
            return getattr(self._real, "encoding", "utf-8")

    def _read_loop(self):
        # Read from the shared buffer; position is always at EOF of what was
        # written so far.  Seeking to EOF then reading gives us all new bytes.
        pos = 0
        while not self._stop.is_set():
            time.sleep(0.1)
            with self._lock:
                self._buf.seek(pos)
                chunk = self._buf.read()
                pos += len(chunk)
                for line in chunk.splitlines():
                    m = self._STEP_RE.search(line)
                    if m:
                        current = int(m.group(1))
                        total = int(m.group(2))
                        _jobs[self._job_id].progress = {"current_step": current, "total_steps": total}

    def __enter__(self):
        self._old_stdout = sys.stdout
        self._old_stderr = sys.stderr
        # Replace BOTH streams with our dual-writer so tqdm (stderr) and any
        # stdout writes during inference all land in the same buffer.
        sys.stdout = self._BothStream(self._buf, self._old_stdout, self._lock, pass_through=False)
        sys.stderr = self._BothStream(self._buf, self._old_stderr, self._lock, pass_through=False)
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        sys.stdout = self._old_stdout
        sys.stderr = self._old_stderr


_model_cache = _ModelCache()


def classify_exception(e: Exception) -> tuple[int, str, str]:
    """
    將例外分類為對應的 HTTP 狀態碼、錯誤代碼與說明。
    回傳 (status_code, error_code, human_readable_message)

    HTTP status code 語義：
      503 GPU_OOM           — GPU 記憶體不足，稍後可重試（附 Retry-After header）
      503 MODEL_UNAVAILABLE — 模型載入失敗，稍後可重試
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

# Swagger 文件用的 responses 描述（套用在所有推論 endpoint）
GPU_ERROR_RESPONSES = {
    429: {
        "description": "Queue 已滿，請稍後重試",
        "content": {
            "application/json": {
                "example": {"detail": {"error_code": "QUEUE_FULL", "message": "Server busy, please retry later"}}
            }
        },
    },
    503: {
        "description": "GPU OOM 或模型載入失敗，稍後可重試（含 `Retry-After: 30` header）",
        "content": {
            "application/json": {
                "examples": {
                    "GPU_OOM": {
                        "summary": "GPU out of memory",
                        "value": {"detail": {"error_code": "GPU_OOM", "message": "GPU out of memory. Free some VRAM and retry."}},
                    },
                    "MODEL_UNAVAILABLE": {
                        "summary": "Model failed to load",
                        "value": {"detail": {"error_code": "MODEL_UNAVAILABLE", "message": "Model loading failed: <reason>"}},
                    },
                }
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

def save_image(image: Image.Image, folder: str, filename: str) -> str:
    path = os.path.join(folder, filename)
    image.save(path)
    return path

# --- Angle 相關映射表 ---
AZIMUTH_MAP = {
    0: "front view", 45: "front-right quarter view", 90: "right side view",
    135: "back-right quarter view", 180: "back view", 225: "back-left quarter view",
    270: "left side view", 315: "front-left quarter view"
}
ELEVATION_MAP = {-30: "low-angle shot", 0: "eye-level shot", 30: "elevated shot", 60: "high-angle shot"}
DISTANCE_MAP = {0.6: "close-up", 1.0: "medium shot", 1.8: "wide shot"}

def snap_to_nearest(value: float, options: List[float]) -> float:
    return min(options, key=lambda x: abs(x - value))

def build_angle_prompt(azimuth: float, elevation: float = 0.0, distance: float = 1.0) -> str:
    az_snap = snap_to_nearest(azimuth, list(AZIMUTH_MAP.keys()))
    el_snap = snap_to_nearest(elevation, list(ELEVATION_MAP.keys()))
    dist_snap = snap_to_nearest(distance, list(DISTANCE_MAP.keys()))
    return f"<sks> {AZIMUTH_MAP[az_snap]} {ELEVATION_MAP[el_snap]} {DISTANCE_MAP[dist_snap]}"

SUPPORTED_IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tiff'}

def _validate_image_upload(file: UploadFile, field_name: str = "file"):
    ext = os.path.splitext(file.filename or '')[1].lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported image type '{ext}' for field '{field_name}'. Must be one of: {sorted(SUPPORTED_IMAGE_EXTENSIONS)}",
        )

# Text2Image 的比例設定
ASPECT_RATIOS = {
    "1:1": (1328, 1328), "16:9": (1664, 928), "9:16": (928, 1664),
    "4:3": (1472, 1104), "3:4": (1104, 1472), "3:2": (1584, 1056), "2:3": (1056, 1584),
}


# =============================================================================
# Lifecycle
# =============================================================================

@app.on_event("startup")
async def _start_gpu_worker():
    asyncio.create_task(_sticky_dispatcher_loop())
    asyncio.create_task(_cleanup_loop())
    logger.info(f"Sticky dispatcher started (queues={list(QUEUE_CONFIGS)}, maxsize={QUEUE_MAX_SIZE})")
    # Must run AFTER uvicorn's dictConfig to take effect (see _reconfigure_uvicorn_access_logger)
    _reconfigure_uvicorn_access_logger()

@app.on_event("shutdown")
async def cleanup():
    shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
    logger.info("Temporary files cleaned up")


# =============================================================================
# Health
# =============================================================================

@app.get("/health")
async def health_check():
    torch_alloc_gb, torch_rsvd_gb, frag_ratio = _get_torch_vram_gb()
    nvml_total_gb = _get_vram_used_gb()  # total GPU usage (all processes) — informational only

    # Per-process VRAM leak: torch-reserved exceeds expected ceiling while idle.
    # Using torch stats (not pynvml) makes this safe for shared-GPU deployments.
    torch_vram_fragmented = (
        torch_rsvd_gb is not None
        and (torch_rsvd_gb - torch_alloc_gb) > TORCH_VRAM_FRAG_LIMIT_GB
        and not _gpu_processing
    )
    body = {
        "device": DEVICE,
        "gpu_busy": _gpu_processing,
        "queues": {
            name: {"size": q.qsize(), "capacity": QUEUE_MAX_SIZE}
            for name, q in _queues.items()
        },
        "active_jobs": len(_jobs),
        # Per-process torch stats (this container only)
        "torch_allocated_gb": round(torch_alloc_gb, 2) if torch_alloc_gb is not None else None,
        "torch_reserved_gb":  round(torch_rsvd_gb,  2) if torch_rsvd_gb  is not None else None,
        "torch_vram_frag_limit_gb": TORCH_VRAM_FRAG_LIMIT_GB,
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
    if torch_vram_fragmented:
        logger.warning(
            f"[Health] VRAM fragmentation: torch_reserved={torch_rsvd_gb:.2f} GB"
            f"> torch_allocated={torch_alloc_gb:.2f}"
            f"by {TORCH_VRAM_FRAG_LIMIT_GB} GB threshold"
        )
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "reason": "torch_vram_leak_detected", **body},
        )

    return {"status": "ok", **body}


# =============================================================================
# MODEL 1: Text-to-Image (Text -> Image)
# =============================================================================

@app.post("/text2img", response_model=JobSubmitResponse, responses=GPU_ERROR_RESPONSES)
@_limiter.limit("15/minute")
async def text_to_image(
    request: Request,
    prompt: str = Form(..., description="生成提示詞"),
    negative_prompt: str = Form("low quality, bad anatomy, blurry, distorted", description="負向提示詞"),
    aspect_ratio: Literal["1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3"] = Form("16:9", description="輸出圖片長寬比"),
    num_steps: int = Form(50, ge=1, le=100, description="擴散步數"),
    cfg_scale: float = Form(4.0, ge=0.0, le=20.0, description="Classifier-free guidance scale"),
    seed: Optional[int] = Form(None, description="Accepted but ignored — each sample uses its own independent random seed"),
    num_samples: int = Form(1, ge=1, le=8, description="一次生成的圖片數量（1–8）"),
    batch_inference: bool = Form(False, description=(
        "True = 以 inference_batch_size 為單位分批生成（速度快，VRAM 需求與 batch size 成比例增加）；"
        "False = 逐張 sequential 生成（預設，VRAM 需求低）"
    )),
    inference_batch_size: int = Form(2, ge=1, le=8, description=(
        "batch_inference=True 時，每次 forward pass 同時生成的圖片數量上限（預設 2）。"
        "num_samples > inference_batch_size 時，自動分批執行。"
    )),
):
    """
    [Model 1] Qwen-Image-2512
    輸入: 純文字 Prompt
    輸出: 生成的圖片
    """
    request_id = str(uuid.uuid4())
    req_dir = os.path.join(OUTPUT_DIR, request_id)
    os.makedirs(req_dir, exist_ok=True)

    width, height = ASPECT_RATIOS[aspect_ratio]
    logger.info(f"[Text2Img] id={request_id} prompt={prompt[:60]!r} size={width}x{height} samples={num_samples}")

    def run_inference():
        _jobs[request_id].status = "sampling"
        try:
            pipe = _model_cache.get("text2img")
            if pipe is None:
                _model_cache.evict()
                log_gpu_memory("before model load")
                logger.info("Loading Qwen-Image-2512...")
                pipe = QwenImagePipeline.from_pretrained(
                    "Qwen/Qwen-Image-2512",
                    torch_dtype=DTYPE
                ).to(DEVICE)
                _model_cache.put("text2img", pipe)
                log_gpu_memory("model loaded")

            seeds = [random.randint(0, MAX_SEED) for _ in range(num_samples)]
            paths = []

            # Baseline VRAM with model loaded (before any inference tensors)
            model_vram_gb = torch.cuda.memory_allocated() / 1024**3 if DEVICE == "cuda" else 0.0
            if DEVICE == "cuda":
                torch.cuda.reset_peak_memory_stats()

            if batch_inference and num_samples > 1:
                # ── Batched mode: forward passes in chunks of inference_batch_size ──
                n_chunks = (num_samples + inference_batch_size - 1) // inference_batch_size
                logger.info(
                    f"[Text2Img] Batch inference: {num_samples} images in {n_chunks} chunk(s) "
                    f"of up to {inference_batch_size}"
                )
                for chunk_idx in range(n_chunks):
                    batch_start = chunk_idx * inference_batch_size
                    batch_seeds = seeds[batch_start : batch_start + inference_batch_size]
                    chunk_size = len(batch_seeds)
                    generators = [torch.Generator(device=DEVICE).manual_seed(s) for s in batch_seeds]
                    logger.info(f"  chunk {chunk_idx + 1}/{n_chunks}: {chunk_size} image(s)")
                    with _DiffusersTqdmMonitor(request_id):
                        chunk_images = pipe(
                            prompt=prompt,
                            negative_prompt=negative_prompt,
                            width=width,
                            height=height,
                            num_inference_steps=num_steps,
                            true_cfg_scale=cfg_scale,
                            num_images_per_prompt=chunk_size,
                            generator=generators,
                        ).images
                    for j, img in enumerate(chunk_images):
                        path = save_image(img, req_dir, f"output_{batch_start + j}.png")
                        paths.append(path)
                if DEVICE == "cuda":
                    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
                    logger.info(
                        f"GPU memory [batch {num_samples} images done]: "
                        f"model_weights={model_vram_gb:.2f} GB  "
                        f"inference_peak={peak_gb:.2f} GB"
                    )
            else:
                # ── Sequential mode (default): one forward pass per image ──
                for i, seed_i in enumerate(seeds):
                    generator = torch.Generator(device=DEVICE).manual_seed(seed_i)
                    logger.info(f"Generating image {i+1}/{num_samples} (seed={seed_i})")
                    with _DiffusersTqdmMonitor(request_id):
                        image = pipe(
                            prompt=prompt,
                            negative_prompt=negative_prompt,
                            width=width,
                            height=height,
                            num_inference_steps=num_steps,
                            true_cfg_scale=cfg_scale,
                            generator=generator
                        ).images[0]
                    path = save_image(image, req_dir, f"output_{i}.png")
                    paths.append(path)

                    if DEVICE == "cuda":
                        peak_gb = torch.cuda.max_memory_allocated() / 1024**3
                        curr_gb = torch.cuda.memory_allocated() / 1024**3
                        logger.info(
                            f"GPU memory [image {i+1}/{num_samples} done]: "
                            f"model_weights={model_vram_gb:.2f} GB  "
                            f"inference_peak={peak_gb:.2f} GB  "
                            f"inference_overhead={peak_gb - model_vram_gb:.2f} GB  "
                            f"current_after={curr_gb:.2f} GB"
                        )
                        torch.cuda.reset_peak_memory_stats()

                    del image

                    # Per-image progress (useful when num_samples > 1)
                    if num_samples > 1:
                        _jobs[request_id].progress = {"current": i + 1, "total": num_samples}

            # Clear progress when all images are done
            _jobs[request_id].progress = None

            urls = [f"/download/{request_id}/output_{i}.png" for i in range(len(paths))]
            flush_gpu()
            return {
                "status": "success",
                "request_id": request_id,
                "urls": urls,
                "seeds": seeds,
            }


        except Exception:
            _model_cache.evict()
            raise

    try:
        queue_pos = await _submit_to_gpu_worker(run_inference, "text2img", request_id, req_dir)
    except HTTPException:
        shutil.rmtree(req_dir, ignore_errors=True)
        raise
    logger.info(f"[Text2Img] id={request_id} queued at position {queue_pos}")
    return {"job_id": request_id, "status": "queued", "queue_position": queue_pos}


# =============================================================================
# MODEL 2: Edit (Image + Prompt -> Image)
# =============================================================================

@app.post("/edit", response_model=JobSubmitResponse, responses=GPU_ERROR_RESPONSES)
@_limiter.limit("15/minute")
async def edit_image(
    request: Request,
    file: UploadFile = File(...),
    prompt: str = Form(..., description="編輯指令"),
    negative_prompt: Optional[str] = Form(None, description="負向提示詞（提供後可啟用 classifier-free guidance）"),
    steps: int = Form(40, ge=1, le=100, description="擴散步數"),
    cfg_scale: float = Form(4.0, ge=0.0, le=20.0, description="Guidance scale"),
    seed: int = Form(42, description="Accepted but ignored — each sample uses its own independent random seed"),
    num_samples: int = Form(1, ge=1, le=6, description="生成結果數量（1–6），每張使用獨立隨機 seed")
):
    """
    [Model 2] Qwen-Image-Edit-2511 (Base Model)
    輸入: 圖片 + Prompt
    功能: 根據文字指令修改圖片內容
    """
    _validate_image_upload(file, "file")

    request_id = str(uuid.uuid4())
    req_dir = os.path.join(OUTPUT_DIR, request_id)
    os.makedirs(req_dir, exist_ok=True)

    input_path = os.path.join(req_dir, "input.png")
    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    logger.info(f"[Edit] id={request_id} prompt={prompt!r} samples={num_samples}")

    def run_inference():
        _jobs[request_id].status = "sampling"
        try:
            pipe = _model_cache.get("edit")
            if pipe is None:
                _model_cache.evict()
                log_gpu_memory("before model load")
                logger.info("Loading Qwen-Image-Edit-2511...")
                pipe = QwenImageEditPlusPipeline.from_pretrained(
                    "Qwen/Qwen-Image-Edit-2511",
                    torch_dtype=DTYPE
                ).to(DEVICE)
                _model_cache.put("edit", pipe)
                log_gpu_memory("model loaded")

            img_obj = Image.open(input_path).convert("RGB")
            seeds = [random.randint(0, MAX_SEED) for _ in range(num_samples)]
            paths = []
            
            # Baseline VRAM with model loaded (before any inference tensors)
            model_vram_gb = torch.cuda.memory_allocated() / 1024**3 if DEVICE == "cuda" else 0.0
            if DEVICE == "cuda":
                torch.cuda.reset_peak_memory_stats()
                
            for i, seed_i in enumerate(seeds):
                generator = torch.Generator(device=DEVICE).manual_seed(seed_i)
                logger.info(f"Editing image {i+1}/{num_samples} (seed={seed_i})")
                pipe_kwargs: dict = dict(
                    image=[img_obj],
                    prompt=prompt,
                    num_inference_steps=steps,
                    true_cfg_scale=cfg_scale,
                    generator=generator,
                    num_images_per_prompt=1,
                )
                if negative_prompt:
                    pipe_kwargs["negative_prompt"] = negative_prompt
                with _DiffusersTqdmMonitor(request_id):
                    output = pipe(**pipe_kwargs).images[0]
                path = save_image(output, req_dir, f"result_{i}.png")
                paths.append(path)

                if DEVICE == "cuda":
                    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
                    curr_gb = torch.cuda.memory_allocated() / 1024**3
                    logger.info(
                        f"GPU memory [image {i+1}/{num_samples} done]: "
                        f"model_weights={model_vram_gb:.2f} GB  "
                        f"inference_peak={peak_gb:.2f} GB  "
                        f"inference_overhead={peak_gb - model_vram_gb:.2f} GB  "
                        f"current_after={curr_gb:.2f} GB"
                    )
                    torch.cuda.reset_peak_memory_stats()
                
                del output

                # Update progress after each image
                if num_samples > 1:
                    _jobs[request_id].progress = {"current": i + 1, "total": num_samples}

            del img_obj
            _jobs[request_id].progress = None
            result_urls = [f"/download/{request_id}/result_{i}.png" for i in range(len(paths))]
            flush_gpu()
            return {
                "status": "success",
                "request_id": request_id,
                "input_url": f"/download/{request_id}/input.png",
                "result_urls": result_urls,
                "seeds": seeds,
            }

        except Exception:
            _model_cache.evict()
            raise

    try:
        queue_pos = await _submit_to_gpu_worker(run_inference, "edit", request_id, req_dir)
    except HTTPException:
        shutil.rmtree(req_dir, ignore_errors=True)
        raise
    logger.info(f"[Edit] id={request_id} queued at position {queue_pos}")
    return {"job_id": request_id, "status": "queued", "queue_position": queue_pos}


# =============================================================================
# MODEL 2: Edit Multi (Multiple Images + 1 Prompt)
# =============================================================================

@app.post("/edit-multi", response_model=JobSubmitResponse, responses=GPU_ERROR_RESPONSES)
@_limiter.limit("15/minute")
async def edit_multi_images(
    request: Request,
    files: List[UploadFile] = File(..., description="上傳多張圖片"),
    prompt: str = Form(..., description="編輯指令"),
    steps: int = Form(40, ge=1, le=100, description="擴散步數"),
    cfg_scale: float = Form(4.0, ge=0.0, le=20.0, description="Guidance scale"),
    seed: int = Form(42, description="RNG seed")
):
    """
    [Model 2]
    輸入: 多張圖片 + Prompt
    功能: 根據文字指令修改圖片內容
    """
    for i, f in enumerate(files):
        _validate_image_upload(f, f"files[{i}]")

    request_id = str(uuid.uuid4())
    req_dir = os.path.join(OUTPUT_DIR, request_id)
    os.makedirs(req_dir, exist_ok=True)

    logger.info(f"[Edit-Multi] id={request_id} images={len(files)} prompt={prompt!r}")

    input_images_pil = []
    input_urls = []

    for i, file in enumerate(files):
        filename = f"input_{i}.png"
        file_path = os.path.join(req_dir, filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        img = Image.open(file_path).convert("RGB")
        input_images_pil.append(img)
        input_urls.append(f"/download/{request_id}/{filename}")

    def run_inference():
        _jobs[request_id].status = "sampling"
        try:
            pipe = _model_cache.get("edit")
            if pipe is None:
                _model_cache.evict()
                log_gpu_memory("before model load")
                logger.info("Loading Qwen-Image-Edit-2511...")
                pipe = QwenImageEditPlusPipeline.from_pretrained(
                    "Qwen/Qwen-Image-Edit-2511",
                    torch_dtype=DTYPE
                ).to(DEVICE)
                _model_cache.put("edit", pipe)
                log_gpu_memory("model loaded")

            generator = torch.Generator(device=DEVICE).manual_seed(seed)
            model_vram_gb = torch.cuda.memory_allocated() / 1024**3 if DEVICE == "cuda" else 0.0
            if DEVICE == "cuda":
                torch.cuda.reset_peak_memory_stats()
            logger.info("Editing stitched image...")
            with _DiffusersTqdmMonitor(request_id):
                output_stitched = pipe(
                    image=input_images_pil,
                    prompt=prompt,
                    num_inference_steps=steps,
                    true_cfg_scale=cfg_scale,
                    generator=generator,
                    num_images_per_prompt=1
                ).images[0]

            output_filename = "result_stitched.png"
            save_image(output_stitched, req_dir, output_filename)
            if DEVICE == "cuda":
                peak_gb = torch.cuda.max_memory_allocated() / 1024**3
                curr_gb = torch.cuda.memory_allocated() / 1024**3
                logger.info(
                    f"GPU memory [edit-multi done]: "
                    f"model_weights={model_vram_gb:.2f} GB  "
                    f"inference_peak={peak_gb:.2f} GB  "
                    f"inference_overhead={peak_gb - model_vram_gb:.2f} GB  "
                    f"current_after={curr_gb:.2f} GB"
                )
            del output_stitched
            flush_gpu()
            return {
                "status": "success",
                "request_id": request_id,
                "count": len(input_urls),
                "inputs": input_urls,
                "results": [f"/download/{request_id}/{output_filename}"],
            }


        except Exception:
            _model_cache.evict()
            raise

    try:
        queue_pos = await _submit_to_gpu_worker(run_inference, "edit", request_id, req_dir)
    except HTTPException:
        shutil.rmtree(req_dir, ignore_errors=True)
        raise
    logger.info(f"[Edit-Multi] id={request_id} queued at position {queue_pos}")
    return {"job_id": request_id, "status": "queued", "queue_position": queue_pos}


# =============================================================================
# MODEL 3: Angle (Image + Angle -> Image)
# =============================================================================

@app.post("/angle", response_model=JobSubmitResponse, responses=GPU_ERROR_RESPONSES)
@_limiter.limit("15/minute")
async def change_angle(
    request: Request,
    file: UploadFile = File(...),
    mode: Literal["custom", "multi"] = Form("custom", description="'custom' for single angle, 'multi' for 3 views (right/back/left)"),
    azimuth: float = Form(0, ge=0.0, le=360.0, description="Horizontal rotation in degrees (0–360); snapped to nearest supported value"),
    elevation: float = Form(0, ge=-30.0, le=60.0, description="Vertical angle in degrees (-30 to 60); snapped to nearest supported value"),
    distance: float = Form(1.0, ge=0.6, le=1.8, description="Camera distance (0.6, 1.0, or 1.8); snapped to nearest supported value"),
):
    """
    [Model 3] Qwen-Image-Edit-2511 + Angle LoRAs
    輸入: 圖片 + 角度參數
    功能: 旋轉物體視角 (需載入 LoRA)
    """
    _validate_image_upload(file, "file")

    request_id = str(uuid.uuid4())
    req_dir = os.path.join(OUTPUT_DIR, request_id)
    os.makedirs(req_dir, exist_ok=True)

    input_path = os.path.join(req_dir, "input.png")
    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    logger.info(f"[Angle] id={request_id} mode={mode}")

    prompts_map = {}
    if mode == "multi":
        prompts_map["right"] = build_angle_prompt(90, 0, 1.0)
        prompts_map["back"] = build_angle_prompt(180, 0, 1.0)
        prompts_map["left"] = build_angle_prompt(270, 0, 1.0)
    else:
        prompts_map["custom"] = build_angle_prompt(azimuth, elevation, distance)

    def run_inference():
        _jobs[request_id].status = "sampling"
        try:
            pipe = _model_cache.get("angle")
            if pipe is None:
                _model_cache.evict()
                log_gpu_memory("before model load")
                logger.info("Loading Qwen-Image-Edit-2511 with LoRAs...")
                pipe = QwenImageEditPlusPipeline.from_pretrained(
                    "Qwen/Qwen-Image-Edit-2511",
                    torch_dtype=DTYPE
                ).to(DEVICE)

                logger.info("Loading adapters (Lightning + Angle)...")
                pipe.load_lora_weights(
                    "lightx2v/Qwen-Image-Edit-2511-Lightning",
                    weight_name="Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
                    adapter_name="lightning"
                )
                pipe.load_lora_weights(
                    "fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA",
                    weight_name="qwen-image-edit-2511-multiple-angles-lora.safetensors",
                    adapter_name="angles"
                )
                pipe.set_adapters(["lightning", "angles"], adapter_weights=[1.0, 1.0])
                _model_cache.put("angle", pipe)
                log_gpu_memory("model + LoRA loaded")

            img_obj = Image.open(input_path).convert("RGB").resize((1024, 1024), Image.LANCZOS)
            results = {}
            seed = random.randint(0, MAX_SEED)

            model_vram_gb = torch.cuda.memory_allocated() / 1024**3 if DEVICE == "cuda" else 0.0
            if DEVICE == "cuda":
                torch.cuda.reset_peak_memory_stats()

            for key, prompt_str in prompts_map.items():
                logger.info(f"Generating view: {key} ({prompt_str})")
                generator = torch.Generator(device=DEVICE).manual_seed(seed)
                with _DiffusersTqdmMonitor(request_id):
                    out_img = pipe(
                        image=[img_obj],
                        prompt=prompt_str,
                        height=1024,
                        width=1024,
                        num_inference_steps=4,
                        generator=generator,
                        guidance_scale=1.0,
                        num_images_per_prompt=1,
                    ).images[0]
                filename = f"output_{key}.png"
                save_image(out_img, req_dir, filename)
                results[key] = f"/download/{request_id}/{filename}"

                if DEVICE == "cuda":
                    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
                    curr_gb = torch.cuda.memory_allocated() / 1024**3
                    logger.info(
                        f"GPU memory [angle view={key} done]: "
                        f"model_weights={model_vram_gb:.2f} GB  "
                        f"inference_peak={peak_gb:.2f} GB  "
                        f"inference_overhead={peak_gb - model_vram_gb:.2f} GB  "
                        f"current_after={curr_gb:.2f} GB"
                    )
                    torch.cuda.reset_peak_memory_stats()

                del out_img

            del img_obj
            flush_gpu()
            # Add original image as output_front
            results["output_front"] = f"/download/{request_id}/input.png"
            return {
                "status": "success",
                "request_id": request_id,
                "results": results,
            }

        except Exception:
            _model_cache.evict()
            raise

    try:
        queue_pos = await _submit_to_gpu_worker(run_inference, "angle", request_id, req_dir)
    except HTTPException:
        shutil.rmtree(req_dir, ignore_errors=True)
        raise
    logger.info(f"[Angle] id={request_id} queued at position {queue_pos}")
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
        for q in _queues.values():
            for i, item in enumerate(list(q._queue)):
                if item[0] == job_id:
                    queue_position = i + 1
                    break
            if queue_position is not None:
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
    logger.info(f"[Cancel] job_id={job_id} cancelled by user request")
    return {"job_id": job_id, "status": "cancelled"}


# =============================================================================
# Common: Download
# =============================================================================

@app.get("/download/{request_id}/{file_name}")
@_limiter.limit("120/minute")
async def download_file(request: Request, request_id: str, file_name: str):
    file_path = os.path.join(OUTPUT_DIR, request_id, file_name)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(file_path)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8190)
