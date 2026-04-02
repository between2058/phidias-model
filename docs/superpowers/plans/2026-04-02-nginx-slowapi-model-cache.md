# Nginx DoS Relaxation + slowapi Rate Limiting + Qwen / P3SAM Model LRU Cache

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Relax nginx to pure DoS protection, add per-endpoint rate limiting via slowapi to all three services (Qwen, ReconViaGen, P3SAM), and eliminate per-request model cold start in qwen_image_api (~10s) and p3sam_api by keeping the most-recently-used model resident in VRAM.

**Architecture:** Nginx handles IP-level connection flooding only (60 r/m). slowapi decorators on each FastAPI endpoint enforce fine-grained per-IP rate limits close to the code. Qwen uses a single-slot `_ModelCache` keyed on pipeline variant (`text2img | edit | angle`). P3SAM uses a single-slot `_ModelCache` keyed on `(point_num, prompt_num, threshold, post_process)` because AutoMask bakes these into `__init__`. ReconViaGen already keeps its model resident (lazy load pattern) and needs no cache changes.

> ⚠️ **VRAM note (GPU 1):** ReconViaGen and P3SAM share GPU 1. ReconViaGen already keeps its model loaded permanently after first use. Adding a P3SAM model cache means **both models reside in GPU 1 VRAM simultaneously**. Verify GPU 1 has sufficient VRAM before deploying Task 7.

**Tech Stack:** nginx 1.27-alpine, FastAPI, slowapi, Python asyncio, HuggingFace diffusers, PyTorch, AutoMask (P3SAM)

---

## File Map

| File | Action | What changes |
|------|--------|-------------|
| `nginx/nginx.conf` | Modify | All three `limit_req_zone` rates 3r/m → 60r/m; all `burst` values → 20 |
| `qwen-image-edit-2511/requirements-api.txt` | Modify | Add `slowapi` |
| `qwen-image-edit-2511/qwen_image_api.py` | Modify | slowapi setup + `_ModelCache` class + refactor all `run_inference()` closures |
| `ReconViaGen/requirements-api.txt` | Modify | Add `slowapi` |
| `ReconViaGen/reconviagen_api.py` | Modify | slowapi setup + `request: Request` on inference endpoints |
| `Hunyuan3D-Part/P3-SAM/requirements-api.txt` | Modify | Add `slowapi` |
| `Hunyuan3D-Part/P3-SAM/demo/p3sam_api.py` | Modify | slowapi setup + `_ModelCache` keyed on AutoMask params + refactor `run_inference_sync()` |

---

## Task 1: Nginx — Relax to DoS-only rate limiting

**Files:**
- Modify: `nginx/nginx.conf`

- [ ] **Step 1: Update all three `limit_req_zone` rates and all `limit_req burst` values**

Replace the three zone declarations and their corresponding `limit_req` lines:

```nginx
# BEFORE
limit_req_zone $binary_remote_addr zone=qwen_limit:10m  rate=3r/m;
limit_req_zone $binary_remote_addr zone=recon_limit:10m rate=3r/m;
limit_req_zone $binary_remote_addr zone=p3sam_limit:10m rate=3r/m;
```

```nginx
# AFTER
limit_req_zone $binary_remote_addr zone=qwen_limit:10m  rate=60r/m;
limit_req_zone $binary_remote_addr zone=recon_limit:10m rate=60r/m;
limit_req_zone $binary_remote_addr zone=p3sam_limit:10m rate=60r/m;
```

Replace all three `limit_req` directives inside `location /` blocks:

```nginx
# qwen server block
limit_req  zone=qwen_limit burst=20 nodelay;

# reconviagen server block
limit_req  zone=recon_limit burst=20 nodelay;

# p3sam server block
limit_req  zone=p3sam_limit burst=20 nodelay;
```

- [ ] **Step 2: Verify nginx config is valid**

```bash
docker run --rm -v $(pwd)/nginx/nginx.conf:/etc/nginx/nginx.conf:ro nginx:1.27-alpine nginx -t
```

Expected output:
```
nginx: the configuration file /etc/nginx/nginx.conf syntax is ok
nginx: configuration file /etc/nginx/nginx.conf test is successful
```

- [ ] **Step 3: Reload nginx inside the running container**

```bash
cd /home/pegaai/Desktop/pegaverse/phidias-repos/3DAI-docker
docker compose exec nginx nginx -s reload
```

Expected: no error output.

- [ ] **Step 4: Smoke-test that 20 rapid requests pass (not 429)**

```bash
for i in $(seq 1 20); do
  curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8190/health
done
```

Expected: 20 lines of `200`. Previously 4th+ request would have returned `429`.

- [ ] **Step 5: Commit**

```bash
cd /home/pegaai/Desktop/pegaverse/phidias-repos/3DAI-docker
git add nginx/nginx.conf
git commit -m "feat(nginx): relax rate limit to 60r/m for DoS-only protection

fine-grained per-endpoint limits will be handled by slowapi in FastAPI"
```

---

## Task 2: slowapi for qwen_image_api

**Files:**
- Modify: `qwen-image-edit-2511/requirements-api.txt`
- Modify: `qwen-image-edit-2511/qwen_image_api.py`

### 2a — Add slowapi dependency

- [ ] **Step 1: Add `slowapi` to requirements**

In `qwen-image-edit-2511/requirements-api.txt`, add under `# ── API server ──`:

```
slowapi
```

Final API server block:
```
# ── API server ────────────────────────────────────────────────────────────────
fastapi
uvicorn[standard]
python-multipart
slowapi
```

### 2b — Wire slowapi into qwen_image_api.py

- [ ] **Step 2: Add imports at the top of `qwen_image_api.py`**

After the existing FastAPI imports block, add:

```python
from fastapi import Request
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
```

- [ ] **Step 3: Create the limiter and wire it to the app**

Place this block immediately after the `app = FastAPI(...)` line:

```python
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
```

- [ ] **Step 4: Add `request: Request` and `@_limiter.limit` to `/text2img`**

slowapi requires `request: Request` as the first parameter of any rate-limited endpoint.

```python
@app.post("/text2img", response_model=Text2ImgResponse, responses=GPU_ERROR_RESPONSES)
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
):
```

- [ ] **Step 5: Add `request: Request` and `@_limiter.limit` to `/edit`**

```python
@app.post("/edit", response_model=EditResponse, responses=GPU_ERROR_RESPONSES)
@_limiter.limit("15/minute")
async def edit_image(
    request: Request,
    file: UploadFile = File(...),
    prompt: str = Form(..., description="編輯指令"),
    steps: int = Form(40, ge=1, le=100, description="擴散步數"),
    cfg_scale: float = Form(4.0, ge=0.0, le=20.0, description="Guidance scale"),
    seed: int = Form(42, description="Accepted but ignored — each sample uses its own independent random seed"),
    num_samples: int = Form(1, ge=1, le=6, description="生成結果數量（1–6），每張使用獨立隨機 seed")
):
```

- [ ] **Step 6: Add `request: Request` and `@_limiter.limit` to `/edit-multi`**

```python
@app.post("/edit-multi", response_model=EditMultiResponse, responses=GPU_ERROR_RESPONSES)
@_limiter.limit("15/minute")
async def edit_multi_images(
    request: Request,
    files: List[UploadFile] = File(..., description="上傳多張圖片"),
    prompt: str = Form(..., description="編輯指令"),
    steps: int = Form(40, ge=1, le=100, description="擴散步數"),
    cfg_scale: float = Form(4.0, ge=0.0, le=20.0, description="Guidance scale"),
    seed: int = Form(42, description="RNG seed")
):
```

- [ ] **Step 7: Add `request: Request` and `@_limiter.limit` to `/angle`**

```python
@app.post("/angle", response_model=AngleResponse, responses=GPU_ERROR_RESPONSES)
@_limiter.limit("15/minute")
async def change_angle(
    request: Request,
    file: UploadFile = File(...),
    mode: Literal["custom", "multi"] = Form("custom", description="'custom' for single angle, 'multi' for 3 views (right/back/left)"),
    azimuth: float = Form(0, ge=0.0, le=360.0, description="Horizontal rotation in degrees (0–360); snapped to nearest supported value"),
    elevation: float = Form(0, ge=-30.0, le=60.0, description="Vertical angle in degrees (-30 to 60); snapped to nearest supported value"),
    distance: float = Form(1.0, ge=0.6, le=1.8, description="Camera distance (0.6, 1.0, or 1.8); snapped to nearest supported value"),
):
```

- [ ] **Step 8: Add `@_limiter.limit` to `/download`**

```python
@app.get("/download/{request_id}/{file_name}")
@_limiter.limit("120/minute")
async def download_file(request: Request, request_id: str, file_name: str):
```

- [ ] **Step 9: Verify syntax without building the full image**

```bash
cd /home/pegaai/Desktop/pegaverse/phidias-repos/3DAI-docker/qwen-image-edit-2511
python3 -c "import ast; ast.parse(open('qwen_image_api.py').read()); print('syntax OK')"
```

Expected: `syntax OK`

- [ ] **Step 10: Commit**

```bash
git add qwen-image-edit-2511/requirements-api.txt qwen-image-edit-2511/qwen_image_api.py
git commit -m "feat(qwen): add slowapi per-endpoint rate limiting

inference: 15/min, download: 120/min, health: unlimited"
```

---

## Task 3: slowapi for reconviagen_api

**Files:**
- Modify: `ReconViaGen/requirements-api.txt`
- Modify: `ReconViaGen/reconviagen_api.py`

### 3a — Add slowapi dependency

- [ ] **Step 1: Add `slowapi` to ReconViaGen requirements**

In `ReconViaGen/requirements-api.txt`, add under `# ── Web framework ──`:

```
# ── Web framework ─────────────────────────────────────────────────────────────
fastapi==0.115.5
uvicorn[standard]==0.32.1
python-multipart==0.0.17
slowapi
```

### 3b — Wire slowapi into reconviagen_api.py

- [ ] **Step 2: Add imports to `reconviagen_api.py`**

After the existing FastAPI imports block:

```python
from fastapi import Request
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
```

- [ ] **Step 3: Create limiter and wire to app**

Immediately after the `app = FastAPI(title="ReconViaGen API")` line:

```python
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
```

- [ ] **Step 4: Add `request: Request` and `@_limiter.limit` to `/generate-single`**

```python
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
```

- [ ] **Step 5: Add `request: Request` and `@_limiter.limit` to `/generate-batch`**

```python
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
```

- [ ] **Step 6: Add `request: Request` and `@_limiter.limit` to `/generate-multi`**

```python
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
```

- [ ] **Step 7: Add `@_limiter.limit` to `/download`**

```python
@app.get("/download/{request_id}/{file_name}")
@_limiter.limit("120/minute")
async def download_file(request: Request, request_id: str, file_name: str):
```

- [ ] **Step 8: Verify syntax**

```bash
cd /home/pegaai/Desktop/pegaverse/phidias-repos/3DAI-docker/ReconViaGen
python3 -c "import ast; ast.parse(open('reconviagen_api.py').read()); print('syntax OK')"
```

Expected: `syntax OK`

- [ ] **Step 9: Commit**

```bash
git add ReconViaGen/requirements-api.txt ReconViaGen/reconviagen_api.py
git commit -m "feat(recon): add slowapi per-endpoint rate limiting

inference: 15/min, download: 120/min, health: unlimited"
```

---

## Task 4: Qwen model LRU cache (eliminate cold start)

**Files:**
- Modify: `qwen-image-edit-2511/qwen_image_api.py`

**Context:** Currently each `run_inference()` closure calls `from_pretrained()` then `del pipe` + `flush_gpu()`. With three pipeline variants (`text2img`, `edit`, `angle`) all requiring ~54 GB VRAM, the GPU can hold exactly one at a time. The cache keeps the last-used pipeline loaded; on a key mismatch it evicts first, then loads.

Cache keys:
- `"text2img"` → `QwenImagePipeline` from `Qwen/Qwen-Image-2512`
- `"edit"` → `QwenImageEditPlusPipeline` from `Qwen/Qwen-Image-Edit-2511` (no LoRA)
- `"angle"` → `QwenImageEditPlusPipeline` + Lightning + Angle LoRA adapters

### 4a — Add the `_ModelCache` class

- [ ] **Step 1: Add `_ModelCache` class after the `flush_gpu()` function**

Place this block immediately after the `flush_gpu()` function definition (around line 224):

```python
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
        except Exception:
            pass
        del self._pipe
        self._pipe = None
        self._key = None
        flush_gpu()


_model_cache = _ModelCache()
```

### 4b — Refactor `/text2img` run_inference

- [ ] **Step 2: Replace `run_inference()` inside `text_to_image`**

Remove the old closure and replace with:

```python
    def run_inference():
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
            for i, seed_i in enumerate(seeds):
                generator = torch.Generator(device=DEVICE).manual_seed(seed_i)
                logger.info(f"Generating image {i+1}/{num_samples} (seed={seed_i})")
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
                del image

            return paths, seeds

        except Exception:
            # On any GPU error, evict model to restore clean VRAM state
            _model_cache.evict()
            raise
```

### 4c — Refactor `/edit` run_inference

- [ ] **Step 3: Replace `run_inference()` inside `edit_image`**

```python
    def run_inference():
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
            for i, seed_i in enumerate(seeds):
                generator = torch.Generator(device=DEVICE).manual_seed(seed_i)
                logger.info(f"Editing image {i+1}/{num_samples} (seed={seed_i})")
                output = pipe(
                    image=[img_obj],
                    prompt=prompt,
                    num_inference_steps=steps,
                    true_cfg_scale=cfg_scale,
                    generator=generator,
                    num_images_per_prompt=1
                ).images[0]
                path = save_image(output, req_dir, f"result_{i}.png")
                paths.append(path)
                del output

            del img_obj
            return paths, seeds

        except Exception:
            _model_cache.evict()
            raise
```

### 4d — Refactor `/edit-multi` run_inference

- [ ] **Step 4: Replace `run_inference()` inside `edit_multi_images`**

```python
    def run_inference():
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
            logger.info("Editing stitched image...")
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
            del output_stitched
            return [f"/download/{request_id}/{output_filename}"]

        except Exception:
            _model_cache.evict()
            raise
```

### 4e — Refactor `/angle` run_inference

- [ ] **Step 5: Replace `run_inference()` inside `change_angle`**

The angle pipeline requires LoRA adapters on top of the edit base. Its cache key is `"angle"` to distinguish it from the plain edit pipeline.

```python
    def run_inference():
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

            for key, prompt_str in prompts_map.items():
                logger.info(f"Generating view: {key} ({prompt_str})")
                generator = torch.Generator(device=DEVICE).manual_seed(seed)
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
                del out_img

            del img_obj
            return results

        except Exception:
            _model_cache.evict()
            raise
```

### 4f — Verify and commit

- [ ] **Step 6: Confirm the old `pipe.to('cpu') / del pipe / flush_gpu()` patterns are gone from run_inference closures**

```bash
grep -n "pipe.to('cpu')\|del pipe\|flush_gpu" \
  /home/pegaai/Desktop/pegaverse/phidias-repos/3DAI-docker/qwen-image-edit-2511/qwen_image_api.py
```

Expected: matches only appear inside `_ModelCache.evict()` and `flush_gpu()` definitions — NOT inside any `run_inference` closure.

- [ ] **Step 7: Verify syntax**

```bash
python3 -c "import ast; ast.parse(open('qwen_image_api.py').read()); print('syntax OK')"
```

Expected: `syntax OK`

- [ ] **Step 8: Commit**

```bash
git add qwen-image-edit-2511/qwen_image_api.py
git commit -m "perf(qwen): add _ModelCache to eliminate per-request model load (~10s cold start)

single-slot LRU keeps last-used pipeline in VRAM; evicts on variant switch
cache keys: text2img | edit | angle (edit+LoRA treated as separate variant)"
```

---

---

## Task 6: slowapi for p3sam_api

**Files:**
- Modify: `Hunyuan3D-Part/P3-SAM/requirements-api.txt`
- Modify: `Hunyuan3D-Part/P3-SAM/demo/p3sam_api.py`

### 6a — Add slowapi dependency

- [ ] **Step 1: Add `slowapi` to P3SAM requirements**

In `Hunyuan3D-Part/P3-SAM/requirements-api.txt`，在 `# ── Web framework ──` 區塊加入：

```
# ── Web framework ─────────────────────────────────────────────────────────────
fastapi==0.115.5
uvicorn[standard]==0.32.1
python-multipart==0.0.17
pydantic==2.10.6
slowapi
```

### 6b — Wire slowapi into p3sam_api.py

- [ ] **Step 2: Add imports**

在現有 FastAPI imports 區塊之後加入：

```python
from fastapi import Request
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
```

- [ ] **Step 3: Create limiter and wire to app**

緊接在 `app = FastAPI(title="P3-SAM 3D Segmentation API")` 之後加入：

```python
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
```

- [ ] **Step 4: Add `request: Request` and `@_limiter.limit` to `/segment`**

```python
@app.post("/segment", response_model=SegmentResponse, responses=GPU_ERROR_RESPONSES)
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
```

- [ ] **Step 5: Add `@_limiter.limit` to `/download`**

```python
@app.get("/download/{request_id}/{file_name}")
@_limiter.limit("120/minute")
async def download_file(request: Request, request_id: str, file_name: str):
```

- [ ] **Step 6: Verify syntax**

```bash
cd /home/pegaai/Desktop/pegaverse/phidias-repos/3DAI-docker/Hunyuan3D-Part/P3-SAM/demo
python3 -c "import ast; ast.parse(open('p3sam_api.py').read()); print('syntax OK')"
```

Expected: `syntax OK`

- [ ] **Step 7: Commit**

```bash
git add Hunyuan3D-Part/P3-SAM/requirements-api.txt Hunyuan3D-Part/P3-SAM/demo/p3sam_api.py
git commit -m "feat(p3sam): add slowapi per-endpoint rate limiting

inference: 15/min, download: 120/min, health: unlimited"
```

---

## Task 7: P3SAM model LRU cache (eliminate cold start)

**Files:**
- Modify: `Hunyuan3D-Part/P3-SAM/demo/p3sam_api.py`

**Context:** 目前每個 `/segment` request 都執行 `load_model_instance()` + `release_model_memory()`，導致每次有 cold start overhead。與 Qwen 不同的是，`AutoMask` 的 `point_num`、`prompt_num`、`threshold`、`post_process` 四個參數在 `__init__` 時就傳入並影響模型行為，因此 cache key 必須包含這四個值的 tuple。大多數 request 使用預設值，命中率應很高。

> ⚠️ **VRAM 確認**：執行本 Task 前，確認 GPU 1 的 VRAM 足夠同時承載 ReconViaGen 模型（已常駐）+ AutoMask 模型。可執行以下指令查看目前用量：
> ```bash
> docker compose exec reconviagen nvidia-smi
> ```

### 7a — Add `_ModelCache` class

- [ ] **Step 1: Add `_ModelCache` class after `release_model_memory()` function**

在 `release_model_memory()` 函式定義之後加入：

```python
class _ModelCache:
    """Single-slot GPU model cache for AutoMask instances.

    Cache key = (point_num, prompt_num, threshold, post_process).
    Evicts (releases GPU memory) when a different key is requested.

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
```

### 7b — Refactor `run_inference_sync` inside `segment_3d`

- [ ] **Step 2: 移除 `segment_3d` 開頭的 `model = None` 殘留變數**

找到並刪除以下這行（在 `request_id = str(uuid.uuid4())` 之前）：

```python
model = None # 初始化變數以便 finally 區塊存取
```

- [ ] **Step 3: Replace `run_inference_sync()` closure**

將 `run_inference_sync` 整個閉包換成以下版本（cache 管理 model 生命週期，不再有 `finally: release_model_memory`）：

```python
        def run_inference_sync():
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

                set_seed(seed)
                logger.info("P3SAM model start segmentation.")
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

                if decimation_applied:
                    _face_ids = transfer_labels(mesh, inference_mesh, _face_ids)
                    return _face_ids, mesh
                else:
                    return _face_ids, _final_mesh

            except Exception:
                # On any error, evict model to restore clean VRAM state
                _model_cache.evict()
                raise
```

### 7c — Verify and commit

- [ ] **Step 4: Confirm old `release_model_memory` call is gone from `run_inference_sync`**

```bash
grep -n "release_model_memory\|finally" \
  /home/pegaai/Desktop/pegaverse/phidias-repos/3DAI-docker/Hunyuan3D-Part/P3-SAM/demo/p3sam_api.py
```

Expected: `release_model_memory` 只出現在函式定義本身（約第 454 行）和 `_ModelCache.evict()` 內，**不應出現在 `run_inference_sync` 的 finally 區塊中**。

- [ ] **Step 5: Verify syntax**

```bash
python3 -c "import ast; ast.parse(open('p3sam_api.py').read()); print('syntax OK')"
```

Expected: `syntax OK`

- [ ] **Step 6: Commit**

```bash
git add Hunyuan3D-Part/P3-SAM/demo/p3sam_api.py
git commit -m "perf(p3sam): add _ModelCache to eliminate per-request AutoMask reload

cache key = (point_num, prompt_num, threshold, post_process)
evicts on parameter change or GPU error to maintain clean VRAM state"
```

---

## Task 8: Rebuild all three services and smoke-test

- [ ] **Step 1: Rebuild all three images**

```bash
cd /home/pegaai/Desktop/pegaverse/phidias-repos/3DAI-docker
docker compose build qwen-image-api reconviagen p3sam
```

Expected: 三個 build 都 exit 0。

- [ ] **Step 2: Bring all services back up**

```bash
docker compose up -d qwen-image-api reconviagen p3sam
```

- [ ] **Step 3: Qwen — 確認 model cache hit log**

送兩次相同類型的 request，確認第二次無 loading：

```bash
docker compose logs qwen-image-api | grep -E "Loading|ModelCache"
```

Expected（第一次 request）：
```
[ModelCache] evicting: ...   ← 若先前有其他 model（或空）
Loading Qwen-Image-Edit-2511...
[ModelCache] stored: edit
```

Expected（第二次同類型 request）：
```
[ModelCache] hit: edit
```
（無 `Loading` 字樣 — cold start 消除）

- [ ] **Step 4: P3SAM — 確認 model cache hit log**

```bash
docker compose logs p3sam | grep -E "Loading|ModelCache"
```

Expected（第一次）：
```
Loading P3SAM model ...
[ModelCache] stored: (100000, 400, 0.95, True)
```

Expected（第二次，相同參數）：
```
[ModelCache] hit: (100000, 400, 0.95, True)
```

- [ ] **Step 5: 確認 slowapi 429 在所有 service 正常觸發**

```bash
# Qwen — 第 16 個 request 應為 RATE_LIMITED
for i in $(seq 1 16); do
  curl -s -o /dev/null -w "%{http_code}\n" \
    -X POST http://localhost:8190/text2img -F "prompt=test"
done

# P3SAM — 第 16 個 request 應為 RATE_LIMITED
for i in $(seq 1 16); do
  curl -s -o /dev/null -w "%{http_code}\n" \
    -X POST http://localhost:5001/segment -F "file=@/dev/null"
done
```

Expected for 16th request（兩個 service）：HTTP 429，body 包含 `"error_code": "RATE_LIMITED"`。

- [ ] **Step 6: 確認 `/health` 不受 rate limit 影響**

```bash
for port in 8190 52069 5001; do
  echo "=== port $port ==="
  for i in $(seq 1 30); do
    curl -s -o /dev/null -w "%{http_code}\n" http://localhost:$port/health
  done
done
```

Expected: 每個 port 均為 30 行 `200`。
