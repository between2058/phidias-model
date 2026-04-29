# Multi-Part GLB Texturing Design

## Problem

The `/texture` endpoint uses `trimesh.load(force='mesh')` which merges multi-part GLBs into a single mesh. The texturing pipeline's `preprocess_mesh` normalizes vertices to [-0.5, 0.5] (center + scale + axis swap), but `postprocess_mesh` only reverses the axis swap — not the centering/scaling. The output is a single normalized mesh with all part structure and original coordinates lost.

## Solution: Shared Voxel + Per-Part Postprocess

Modify only `trellis2_api.py`. Do not touch pipeline core code.

### Data Flow

```
Load GLB Scene
  ├─ Extract parts + world transforms
  ▼
Merge all parts (with transforms) → full mesh
  │
  ▼  Pipeline steps 1-4 (run ONCE on merged mesh)
  preprocess_mesh → encode_shape_slat → sample_tex_slat → decode_tex_slat
  │
  │  Shared PBR voxel grid (whole object)
  │
  ▼  Per-part postprocess
  For each part:
    ① preprocess with SAME center/scale as merged mesh
    ② postprocess_mesh(part, shared_pbr_voxel) → textured part
    ③ Reverse center/scale → restore to original world coords
  │
  ▼
Assemble into trimesh.Scene → export GLB
```

### Key Decisions

- GPU-heavy work (encode/sample/decode) runs once on merged mesh
- postprocess_mesh (UV unwrap + rasterization) runs per-part — relatively cheap
- Each part preprocessed with the merged mesh's center/scale (same normalized space)
- Output as trimesh.Scene preserving part structure
- Single-part GLBs fall through to existing pipeline.run() — no behavior change

### New Code (in trellis2_api.py only)

1. `load_glb_as_scene(path)` — load GLB, return (parts, transforms, merged_mesh) or single Trimesh
2. `texture_multipart(tex_pipeline, parts, merged_mesh, image, ...)` — shared voxel + per-part postprocess + coord restoration + Scene assembly
3. Modified `/texture` and `/texture-multiview` — detect multi-part → new path; single-part → original path

### Out of Scope

- No changes to `trellis2_texturing.py`
- No new API endpoints
- No part naming/metadata preservation
