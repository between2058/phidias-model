# 3DAI Production Refactor Plan

## Context

三個 GPU inference API 的 production 改造計畫，目標是讓它們能在只有兩張 RTX Pro 6000（各 ~95.6 GB VRAM）的地端環境穩定上線。

- **Qwen card（專用）**：`qwen-image-edit-2511/qwen_image_api.py`
- **Shared card**：`ReconViaGen/reconviagen_api.py` + `Hunyuan3D-Part/P3-SAM/demo/p3sam_api.py`

---

## Hardware 參數

| 項目 | 數值 |
|------|------|
| 每張卡 VRAM | 97887 MiB ≈ 95.6 GB |
| Qwen 每個 model 的 VRAM 峰值 | 53–54 GB |
| Qwen 最多同時在 VRAM 的 model 數 | 1（53+53 > 95.6 GB） |
| Shared card VRAM 門控上限 | 40 GB |
| Qwen card VRAM 安全閾值 | 88 GB |

---

## Qwen Model 基準數據（來自實測 log）

| Model | 平均總耗時 | GPU 推論時間 | Model Load 時間 |
|-------|-----------|-------------|----------------|
| `text2img` | ~85s | ~50–55s (50 steps, 1.0–1.1s/it) | ~5–42s (波動大) |
| `edit` | ~70s | ~31s (40 steps) | ~5–42s (波動大) |
| `angle` | ~60s | ~12s (4 steps, Lightning LoRA, 3 views) | ~22s |

**結論**：model load 的時間波動是主要瓶頸，sticky dispatcher 的核心價值是消滅 model switch 的空窗期。

---

## Qwen API Endpoints 對應的 Model

| Endpoint | Model Key | 底層 Pipeline |
|----------|-----------|--------------|
| `POST /text2img` | `text2img` | `QwenImagePipeline` (Qwen/Qwen-Image-2512) |
| `POST /edit` | `edit` | `QwenImageEditPlusPipeline` (Qwen/Qwen-Image-Edit-2511) |
| `POST /edit-multi` | `edit` | 同上（共用 cache key） |
| `POST /angle` | `angle` | `QwenImageEditPlusPipeline` + Lightning LoRA + Angle LoRA |

`edit` 和 `edit-multi` 共用同一個 queue（相同 model，cache key 都是 `"edit"`）。

---

## 實作項目（依優先順序）

### 1. Polling Job System（三個 API 全部）

**最高優先，其他項目疊在這上面。**

#### 設計

- `POST` inference endpoint **立刻回傳** `{ job_id, status: "queued" }`，不再 block 等結果
- `GET /jobs/{job_id}` 回傳 job 狀態
- `/download` endpoint 不變（結果好了再呼叫）

#### Job 狀態流

```
queued → processing → completed
                    ↘ failed
```

#### Response Schema（三個 API 統一格式）

```python
# POST inference endpoint 立刻回傳：
{
    "job_id": "uuid",
    "status": "queued",
    "queue_position": int  # 目前在 queue 中的位置（1-based）
}

# GET /jobs/{job_id} 回傳：
{
    "job_id": "uuid",
    "status": "queued" | "processing" | "completed" | "failed",
    "queue_position": int | null,   # 只有 queued 時有值
    "created_at": "ISO8601",
    "result": { ... } | null,       # 完成時填入，格式與原 sync response 相同
    "error": { "error_code": str, "message": str } | null  # failed 時填入
}
```

#### In-Memory Job Store

```python
from dataclasses import dataclass, field
from typing import Any, Optional
import datetime

@dataclass
class JobRecord:
    job_id: str
    status: str          # "queued" | "processing" | "completed" | "failed"
    created_at: datetime.datetime
    result: Optional[Any] = None
    error: Optional[dict] = None
    output_dir: Optional[str] = None  # 用於 TTL cleanup

_jobs: dict[str, JobRecord] = {}
```

#### 注意事項

- `asyncio.shield(future)` 依然使用，polling 只是讓 HTTP 連線立刻釋放，GPU queue 內部機制不變
- Queue full (429) 的判斷依然在 submit 時做，立刻回傳 429，不建立 job record
- `GET /jobs/{job_id}` 對不存在的 job_id 回傳 404

---

### 2. TTL Cleanup（與 Polling 一起實作）

- Job 完成後保留 **1.5 小時**（90 分鐘）
- 啟動一個 background asyncio task（在 `@app.on_event("startup")` 裡建立），每 **30 分鐘**掃描一次 `_jobs`
- Cleanup 邏輯：`now - job.created_at > 90min` → 刪除 `job.output_dir`（`shutil.rmtree`）→ 從 `_jobs` dict 移除
- 只清理 `completed` 和 `failed` 的 job，`queued` 和 `processing` 的不動

```python
async def _cleanup_loop():
    while True:
        await asyncio.sleep(30 * 60)  # 每 30 分鐘
        cutoff = datetime.datetime.now() - datetime.timedelta(minutes=90)
        to_delete = [
            jid for jid, job in list(_jobs.items())
            if job.status in ("completed", "failed") and job.created_at < cutoff
        ]
        for jid in to_delete:
            job = _jobs.pop(jid, None)
            if job and job.output_dir:
                shutil.rmtree(job.output_dir, ignore_errors=True)
```

---

### 3. pynvml VRAM 門控（P3SAM + ReconViaGen 共用卡）

- **只對 P3SAM 和 ReconViaGen 實作**，不對 Qwen 實作（Qwen 專用卡，GPU semaphore 已序列化）
- 在 `_submit_to_gpu_worker()` 的 queue full 判斷之後、`_infer_queue.put()` 之前做 VRAM 檢查
- 使用 `pynvml` 查詢整張卡的 used VRAM（可看到另一個 process 的用量）

```python
import pynvml

def _check_vram_available(limit_gb: float = 40.0) -> bool:
    """Return True if used VRAM is below limit. False = reject job."""
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        used_gb = info.used / 1024**3
        return used_gb < limit_gb
    except Exception:
        return True  # nvml 查不到時放行（fail open）

# 在 _submit_to_gpu_worker 中：
if not _check_vram_available(limit_gb=40.0):
    raise HTTPException(
        status_code=503,
        detail={"error_code": "VRAM_LIMIT_EXCEEDED",
                "message": "GPU memory limit reached, please retry later"},
        headers={"Retry-After": "30"},
    )
```

- 確認 `pynvml` 已加入 requirements（`pip install nvidia-ml-py`）
- `nvmlDeviceGetHandleByIndex(0)` 假設只有一張 GPU per container，若有多張要確認 index

---

### 4. Qwen Sticky Multi-Queue Dispatcher

**只對 `qwen_image_api.py` 實作，ReconViaGen 和 P3SAM 維持單一 queue。**

#### 三個 Queue 設定

| Queue | 對應 Endpoints | MAX_WAIT_S | 說明 |
|-------|---------------|-----------|------|
| `text2img` | `/text2img` | 180s | 用量最少，可等較久 |
| `edit` | `/edit`, `/edit-multi` | 120s | 用量最多，優先服務 |
| `angle` | `/angle` | 45s | GPU 計算只需 ~12s，感知快，不應等太久 |

```python
IDLE_GRACE_S = 3.0   # current queue 空了幾秒且其他有 job 才切換
QUEUE_MAX_SIZE = 3   # 每個 queue 的最大等待數（維持現有值）
```

#### Queue 資料結構

```python
from dataclasses import dataclass, field

QUEUE_CONFIGS = {
    "text2img": {"max_wait_s": 180},
    "edit":     {"max_wait_s": 120},
    "angle":    {"max_wait_s":  45},
}

# 每個 queue 是 asyncio.Queue，存放 (future, sync_fn, enqueue_time)
_queues: dict[str, asyncio.Queue] = {
    name: asyncio.Queue(maxsize=QUEUE_MAX_SIZE) for name in QUEUE_CONFIGS
}
```

#### Dispatcher 邏輯（pseudo-code）

```python
async def _sticky_dispatcher_loop():
    current_queue_name = None
    last_job_time = None

    while True:
        # 找出所有有 job 的 queue
        non_empty = {name: q for name, q in _queues.items() if not q.empty()}

        if not non_empty:
            await asyncio.sleep(0.05)
            continue

        # 初始化：選第一個有 job 的 queue
        if current_queue_name is None or _queues[current_queue_name].empty():
            idle_secs = (time.monotonic() - last_job_time) if last_job_time else 0
            should_switch = (
                current_queue_name is None
                or _queues[current_queue_name].empty() and idle_secs >= IDLE_GRACE_S
            )
            if should_switch:
                current_queue_name = _pick_next_queue(non_empty, current_queue_name)

        # 檢查是否有其他 queue 的 job 等待超過 MAX_WAIT_S（starvation 防護）
        for name, q in non_empty.items():
            if name == current_queue_name:
                continue
            oldest_wait = _get_oldest_wait_time(q)
            if oldest_wait > QUEUE_CONFIGS[name]["max_wait_s"]:
                current_queue_name = name  # 強制切換
                break

        # 取 job 並執行
        try:
            future, sync_fn, _ = _queues[current_queue_name].get_nowait()
        except asyncio.QueueEmpty:
            await asyncio.sleep(0.05)
            continue

        last_job_time = time.monotonic()
        # ... 交給 GPU worker 執行（與現有 _gpu_worker_loop 邏輯相同）
```

`_pick_next_queue`：從有 job 的 queue 中，優先選等待時間最長的那個（防止初始化時亂選）。

#### Submit 函式改變

原本 `_submit_to_gpu_worker(sync_fn)` 改為 `_submit_to_gpu_worker(sync_fn, queue_name: str)`，依 endpoint 傳入對應的 queue name：

- `/text2img` → `queue_name="text2img"`
- `/edit`, `/edit-multi` → `queue_name="edit"`
- `/angle` → `queue_name="angle"`

---

### 5. Qwen VRAM 安全閾值（88 GB）

在 Qwen 的 `_submit_to_gpu_worker` 加入 VRAM 檢查，閾值 **88 GB**（留 ~8 GB 給 driver + 推論暫存 tensor）。

使用與 P3SAM/ReconViaGen 相同的 `_check_vram_available` 函式，但閾值不同。

---

## 不實作的項目（已確認排除）

| 項目 | 排除原因 |
|------|---------|
| True batch call for `num_samples` | Qwen 每個 model 峰值 53–54 GB，4–6 samples 的 batch 有 OOM 風險（headroom 不足），保留 sequential loop |
| Dynamic batching（跨 request） | 複雜度高，不同 aspect_ratio/steps 難以合併，OOM 風險高 |
| SSE / WebSocket 推播 | Short polling 已足夠，不增加架構複雜度 |
| Redis / 外部共享狀態 | Single instance，in-memory job store 已足夠 |
| ReconViaGen / P3SAM sticky dispatcher | 各只有一個 model，不需要 sticky |

---

## 現有程式碼中已實作、不需要改動的部分

- Single GPU worker loop + `asyncio.Semaphore(1)` 序列化
- Queue max size + 429 QUEUE_FULL
- Inference timeout + 504 INFERENCE_TIMEOUT
- Per-IP rate limiting (slowapi)
- `_ModelCache` single-slot eviction（Qwen, P3SAM）
- `classify_exception`（OOM, disk full 分類）
- GPU memory logging
- Health endpoint
- Logging（Taiwan timezone, rotating file handlers, health check filter）

---

## Caller App 須知

Polling 架構上線後，所有 inference endpoint 不再 block，caller app 需要：

1. `POST /text2img`（或其他 inference endpoint）→ 拿 `job_id`
2. 每 3–5 秒 `GET /jobs/{job_id}` 直到 `status == "completed"`
3. 從 `result` 欄位取 URL，再呼叫 `/download/{request_id}/{file_name}`

對於 `text2img → angle` 這種序列 use case（angle 需要 text2img 的輸出圖片），兩個 job **仍然必須序列提交**（先等 text2img 完成拿到圖片，才能提交 angle）。polling 解決的是 HTTP 連線 timeout 問題，不改變 GPU 執行序列。

---

## 檔案對應

```
3DAI-docker/
├── qwen-image-edit-2511/qwen_image_api.py     # 改動最多（sticky dispatcher + polling）
├── ReconViaGen/reconviagen_api.py             # polling + pynvml VRAM 門控
└── Hunyuan3D-Part/P3-SAM/demo/p3sam_api.py   # polling + pynvml VRAM 門控
```
