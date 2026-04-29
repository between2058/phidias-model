# Multi-Part GLB Texturing Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `/texture` and `/texture-multiview` correctly handle multi-part GLBs by texturing with shared voxels and per-part postprocessing, preserving part structure and original coordinates.

**Architecture:** Load GLB as Scene, extract parts with world transforms, merge for shared encode/sample/decode (once), then run postprocess_mesh per-part using the merged mesh's normalization params. Reverse the normalization on each textured part and assemble into a Scene for export. Single-part GLBs fall through to existing `pipeline.run()`.

**Tech Stack:** trimesh (Scene/graph), existing Trellis2TexturingPipeline methods (preprocess_mesh, encode_shape_slat, sample_tex_slat, decode_tex_slat, postprocess_mesh), numpy, torch.

---

## Chunk 1: Implementation

### Task 1: Add helper functions to trellis2_api.py

**Files:**
- Modify: `trellis2_api.py:24` (add import)
- Modify: `trellis2_api.py:105-106` (add 3 helper functions after `export_mesh_to_glb`)

- [ ] **Step 1: Add trimesh import at top of file**

After line 24 (`import o_voxel`), add:

```python
import trimesh as _trimesh
```

Remove the `import trimesh as _trimesh` lines from inside `texture_mesh` (line 289), `texture_mesh_multiview` (line 343), and `_load_and_process_mesh` (line 398).

- [ ] **Step 2: Add `load_glb_parts()` helper**

Insert after `export_mesh_to_glb` function (after line 105):

```python
def load_glb_parts(path: str):
    """Load GLB and return (parts, merged_mesh, is_multipart).

    For multi-part GLBs: extracts each geometry with its world transform applied,
    returns list of individual Trimesh objects and a concatenated merged mesh.
    For single-part GLBs: returns the mesh directly.

    Returns:
        (parts, merged, is_multipart) where:
        - parts: list[trimesh.Trimesh] — each part in world space
        - merged: trimesh.Trimesh — all parts concatenated (same as parts[0] if single)
        - is_multipart: bool
    """
    loaded = _trimesh.load(path, process=False)
    if isinstance(loaded, _trimesh.Trimesh):
        return [loaded], loaded, False
    if isinstance(loaded, _trimesh.Scene):
        parts = [g for g in loaded.dump(concatenate=False)
                 if isinstance(g, _trimesh.Trimesh)]
        if not parts:
            raise ValueError("No mesh geometry found in file")
        if len(parts) == 1:
            return parts, parts[0], False
        for i, p in enumerate(parts):
            ctr = (p.vertices.max(axis=0) + p.vertices.min(axis=0)) / 2
            logger.info(f"  Part {i}: {len(p.vertices)} verts, center={ctr.tolist()}")
        merged = _trimesh.util.concatenate(parts)
        logger.info(f"Merged {len(parts)} parts -> {len(merged.vertices)} verts")
        return parts, merged, True
    raise ValueError(f"Unexpected type from trimesh.load: {type(loaded)}")
```

- [ ] **Step 3: Add `preprocess_mesh_with_params()` helper**

Insert after `load_glb_parts`:

```python
def preprocess_mesh_with_params(mesh, center, scale):
    """Preprocess mesh using externally-provided center and scale.

    Replicates Trellis2TexturingPipeline.preprocess_mesh() but uses the
    caller's center/scale so that multiple parts share the same normalization.
    """
    vertices = mesh.vertices.copy()
    vertices = (vertices - center) * scale
    tmp = vertices[:, 1].copy()
    vertices[:, 1] = -vertices[:, 2]
    vertices[:, 2] = tmp
    return _trimesh.Trimesh(vertices=vertices, faces=mesh.faces, process=False)
```

- [ ] **Step 4: Add `texture_multipart()` helper**

Insert after `preprocess_mesh_with_params`:

```python
def texture_multipart(pipe, parts, merged_mesh, image, seed=42,
                      tex_slat_sampler_params=None, resolution=1024,
                      texture_size=2048):
    """Texture a multi-part mesh: shared voxels, per-part postprocess.

    Steps:
    1. Compute normalization from merged mesh (same center/scale for all parts)
    2. Preprocess + encode + sample + decode on merged mesh (once)
    3. For each part: preprocess with shared params → postprocess with shared voxels
    4. Reverse normalization on each textured part
    5. Assemble into trimesh.Scene
    """
    if tex_slat_sampler_params is None:
        tex_slat_sampler_params = {}

    # --- Step 1: compute normalization params from merged mesh ---
    verts = merged_mesh.vertices
    vmin, vmax = verts.min(axis=0), verts.max(axis=0)
    center = (vmin + vmax) / 2
    scale = 0.99999 / (vmax - vmin).max()
    logger.info(f"Multipart normalization: center={center.tolist()}, scale={scale:.6f}")

    # --- Step 2: encode/sample/decode on merged mesh (GPU-heavy, once) ---
    image = pipe.preprocess_image(image)
    merged_preprocessed = preprocess_mesh_with_params(merged_mesh, center, scale)
    torch.manual_seed(seed)
    cond_res = 512 if resolution == 512 else 1024
    cond = pipe.get_cond([image], cond_res)
    shape_slat = pipe.encode_shape_slat(merged_preprocessed, resolution)
    tex_model = pipe.models[f'tex_slat_flow_model_{cond_res}']
    tex_slat = pipe.sample_tex_slat(cond, tex_model, shape_slat, tex_slat_sampler_params)
    pbr_voxel = pipe.decode_tex_slat(tex_slat)

    # --- Step 3 & 4: per-part postprocess + coordinate restoration ---
    textured_parts = []
    for i, part in enumerate(parts):
        logger.info(f"Postprocessing part {i}/{len(parts)} ({len(part.vertices)} verts)...")
        part_preprocessed = preprocess_mesh_with_params(part, center, scale)
        textured = pipe.postprocess_mesh(part_preprocessed, pbr_voxel, resolution, texture_size)
        # postprocess_mesh already reversed the axis swap (Z-up → Y-up).
        # Now reverse the center/scale normalization:
        textured.vertices = textured.vertices / scale + center
        textured_parts.append(textured)

    # --- Step 5: assemble Scene ---
    scene = _trimesh.Scene()
    for i, part in enumerate(textured_parts):
        scene.add_geometry(part, node_name=f"part_{i}")

    return scene
```

- [ ] **Step 5: Commit helpers**

```bash
git add trellis2_api.py
git commit -m "feat: add multi-part GLB loading and texturing helpers"
```

---

### Task 2: Update /texture endpoint

**Files:**
- Modify: `trellis2_api.py` — the `texture_mesh` function (currently lines 280-326)

- [ ] **Step 1: Replace the texture endpoint implementation**

Replace the body of `texture_mesh` (lines 288-326) with:

```python
    """Texture an existing mesh with a reference image."""
    try:
        request_id = str(uuid.uuid4())
        req_dir = os.path.join(OUTPUT_DIR, request_id)
        os.makedirs(req_dir, exist_ok=True)

        img_path = os.path.join(req_dir, "ref.png")
        with open(img_path, "wb") as buf:
            shutil.copyfileobj(file.file, buf)
        image = Image.open(img_path)

        mesh_path = os.path.join(req_dir, f"input_mesh{os.path.splitext(mesh_file.filename)[1]}")
        with open(mesh_path, "wb") as buf:
            shutil.copyfileobj(mesh_file.file, buf)
        parts, merged, is_multipart = load_glb_parts(mesh_path)

        async with gpu_lock:
            await run_in_threadpool(ensure_model_loaded)
            logger.info(f"[{request_id}] Texturing mesh (multipart={is_multipart}, {len(parts)} parts)...")

            def _run():
                out_path = os.path.join(req_dir, "output.glb")
                if is_multipart:
                    scene = texture_multipart(
                        tex_pipeline, parts, merged, image,
                        seed=seed, resolution=resolution, texture_size=texture_size,
                    )
                    scene.export(out_path)
                else:
                    result = tex_pipeline.run(
                        merged, image, seed=seed,
                        resolution=resolution, texture_size=texture_size,
                    )
                    result.export(out_path)
                return out_path

            out_path = await run_in_threadpool(_run)
            log_gpu_memory("after texture")
            torch.cuda.empty_cache()

        return {
            "request_id": request_id,
            "glb_url": f"/download/{request_id}/output.glb",
        }
    except Exception as e:
        logger.error(f"Texture failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
```

- [ ] **Step 2: Commit**

```bash
git add trellis2_api.py
git commit -m "feat: /texture endpoint handles multi-part GLBs"
```

---

### Task 3: Update /texture-multiview endpoint

**Files:**
- Modify: `trellis2_api.py` — the `texture_mesh_multiview` function

- [ ] **Step 1: Add `texture_multipart_multiview()` helper**

Insert after `texture_multipart`:

```python
def texture_multipart_multiview(pipe, parts, merged_mesh,
                                front_image, back_image=None,
                                left_image=None, right_image=None,
                                seed=42, tex_slat_sampler_params=None,
                                resolution=1024, texture_size=2048,
                                front_axis='z', blend_temperature=2.0):
    """Multi-view version of texture_multipart.

    Shares the same voxel generation across all parts.
    Uses the multiview sampler from run_multiview for tex_slat generation.
    """
    import random
    if tex_slat_sampler_params is None:
        tex_slat_sampler_params = {}

    # --- Normalization from merged mesh ---
    verts = merged_mesh.vertices
    vmin, vmax = verts.min(axis=0), verts.max(axis=0)
    center = (vmin + vmax) / 2
    scale = 0.99999 / (vmax - vmin).max()

    # --- Preprocess images ---
    views_dict = {'front': front_image}
    if back_image is not None: views_dict['back'] = back_image
    if left_image is not None: views_dict['left'] = left_image
    if right_image is not None: views_dict['right'] = right_image
    views_list = list(views_dict.keys())
    views_dict = {k: pipe.preprocess_image(v) for k, v in views_dict.items()}

    # --- Encode merged mesh ---
    merged_preprocessed = preprocess_mesh_with_params(merged_mesh, center, scale)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cond_res = 512 if resolution == 512 else 1024
    conds = {v: pipe.get_cond([img], cond_res) for v, img in views_dict.items()}
    shape_slat = pipe.encode_shape_slat(merged_preprocessed, resolution)

    # --- Multi-view tex slat sampling (from run_multiview logic) ---
    std = torch.tensor(pipe.shape_slat_normalization['std'])[None].to(shape_slat.device)
    mean = torch.tensor(pipe.shape_slat_normalization['mean'])[None].to(shape_slat.device)
    shape_slat_normalized = (shape_slat - mean) / std

    flow_model = pipe.models[f'tex_slat_flow_model_{cond_res}']
    in_channels = flow_model.in_channels
    noise = shape_slat.replace(
        feats=torch.randn(shape_slat.coords.shape[0],
                          in_channels - shape_slat.feats.shape[1]).to(pipe.device)
    )

    from trellis2.pipelines.samplers import FlowEulerMultiViewGuidanceIntervalSampler
    sampler = FlowEulerMultiViewGuidanceIntervalSampler(
        sigma_min=pipe.tex_slat_sampler.sigma_min,
        resolution=flow_model.resolution,
    )
    sampler_params = {**pipe.tex_slat_sampler_params, **tex_slat_sampler_params}
    slat = sampler.sample(
        flow_model, noise, conds=conds, views=views_list,
        front_axis=front_axis, blend_temperature=blend_temperature,
        concat_cond=shape_slat_normalized,
        **sampler_params, verbose=True, tqdm_desc="Sampling texture SLat (MultiView)",
    ).samples

    std_t = torch.tensor(pipe.tex_slat_normalization['std'])[None].to(slat.device)
    mean_t = torch.tensor(pipe.tex_slat_normalization['mean'])[None].to(slat.device)
    slat = slat * std_t + mean_t
    pbr_voxel = pipe.decode_tex_slat(slat)

    # --- Per-part postprocess + restore ---
    textured_parts = []
    for i, part in enumerate(parts):
        logger.info(f"Postprocessing part {i}/{len(parts)} ({len(part.vertices)} verts)...")
        part_preprocessed = preprocess_mesh_with_params(part, center, scale)
        textured = pipe.postprocess_mesh(part_preprocessed, pbr_voxel, resolution, texture_size)
        textured.vertices = textured.vertices / scale + center
        textured_parts.append(textured)

    scene = _trimesh.Scene()
    for i, part in enumerate(textured_parts):
        scene.add_geometry(part, node_name=f"part_{i}")
    return scene
```

- [ ] **Step 2: Update the texture-multiview endpoint**

Replace the body of `texture_mesh_multiview` with:

```python
    """Texture an existing mesh with multi-view reference images."""
    try:
        request_id = str(uuid.uuid4())
        req_dir = os.path.join(OUTPUT_DIR, request_id)
        os.makedirs(req_dir, exist_ok=True)

        def _save(upload, name):
            if upload is None:
                return None
            path = os.path.join(req_dir, f"{name}.png")
            with open(path, "wb") as buf:
                shutil.copyfileobj(upload.file, buf)
            return Image.open(path)

        front_img = _save(front, "front")
        back_img = _save(back, "back")
        left_img = _save(left, "left")
        right_img = _save(right, "right")

        mesh_path = os.path.join(req_dir, f"input_mesh{os.path.splitext(mesh_file.filename)[1]}")
        with open(mesh_path, "wb") as buf:
            shutil.copyfileobj(mesh_file.file, buf)
        parts, merged, is_multipart = load_glb_parts(mesh_path)

        async with gpu_lock:
            await run_in_threadpool(ensure_model_loaded)
            logger.info(f"[{request_id}] Texturing mesh (multi-view, multipart={is_multipart}, {len(parts)} parts)...")

            def _run():
                out_path = os.path.join(req_dir, "output.glb")
                if is_multipart:
                    scene = texture_multipart_multiview(
                        tex_pipeline, parts, merged,
                        front_image=front_img, back_image=back_img,
                        left_image=left_img, right_image=right_img,
                        seed=seed, resolution=resolution, texture_size=texture_size,
                        front_axis=front_axis, blend_temperature=blend_temperature,
                    )
                    scene.export(out_path)
                else:
                    result = tex_pipeline.run_multiview(
                        merged, front_image=front_img, back_image=back_img,
                        left_image=left_img, right_image=right_img,
                        seed=seed, resolution=resolution, texture_size=texture_size,
                        front_axis=front_axis, blend_temperature=blend_temperature,
                    )
                    result.export(out_path)
                return out_path

            out_path = await run_in_threadpool(_run)
            log_gpu_memory("after texture-multiview")
            torch.cuda.empty_cache()

        return {
            "request_id": request_id,
            "glb_url": f"/download/{request_id}/output.glb",
        }
    except Exception as e:
        logger.error(f"Texture-multiview failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
```

- [ ] **Step 3: Commit**

```bash
git add trellis2_api.py
git commit -m "feat: /texture-multiview endpoint handles multi-part GLBs"
```

---

### Task 4: Update API docs

**Files:**
- Modify: `docs/API.md`

- [ ] **Step 1: Add multi-part GLB note to /texture and /texture-multiview sections**

In the `/texture` section, after the cURL example, add:

```markdown
**Multi-Part GLB 支援：**

當輸入的 mesh 為多零件 GLB 時，API 自動偵測並：
1. 套用各零件的 scene graph transform
2. 合併後統一生成 PBR voxel（GPU 只跑一次）
3. 每個零件獨立 UV unwrap + 貼圖取樣
4. 還原各零件原始座標
5. 輸出保留零件結構的多零件 GLB
```

Add the same note to the `/texture-multiview` section.

- [ ] **Step 2: Commit**

```bash
git add docs/API.md
git commit -m "docs: add multi-part GLB support note to texture endpoints"
```

---

### Task 5: Final push

- [ ] **Step 1: Push all commits**

```bash
git push
```
