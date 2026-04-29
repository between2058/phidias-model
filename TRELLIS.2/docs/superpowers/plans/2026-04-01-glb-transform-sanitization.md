# GLB Transform Sanitization & Denormalize Fix

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix texture endpoints so output GLB preserves the original mesh size and position, regardless of transform structure (hidden scale, cameras, single/multipart).

**Architecture:** Add a `_detect_scene_scale()` helper that decomposes transform matrices to find embedded scale factors. Modify `load_glb_parts()` to strip detected scale and filter non-mesh nodes. Add denormalize to the single-mesh path and the `_split_and_assemble` fallback path. All changes in `trellis2_api.py` only — no pipeline library modifications.

**Tech Stack:** trimesh, numpy, scipy (existing deps)

---

## Background

Three related bugs in the texture endpoints:

| # | Bug | Root cause |
|---|-----|-----------|
| 1 | Single mesh output is normalized to `[-0.5, 0.5]` at origin | `pipeline.run()` normalizes but never denormalizes; multipart path has `_split_and_assemble` but single path doesn't |
| 2 | GLBs with scale in transforms produce 280K-range or wrongly-sized output | `apply_transform` bakes scale into vertices; denormalize restores to scaled world coords instead of intended local scale |
| 3 | Camera/light in GLB → only 1 mesh part → falls into single-mesh path → hits bug #1 | `len(parts) <= 1` check doesn't distinguish "genuinely single mesh" from "single mesh + non-mesh nodes" |

All three are fixed by Blender re-export because Blender strips scale from transforms and removes non-mesh nodes. This plan replicates that behavior in code.

## File Structure

All changes are in a single file:

- **Modify:** `trellis2_api.py:193-440` (load_glb_parts + helper functions + texture_multipart functions)
- **Create:** `tests/test_glb_transforms.py` (unit tests for transform handling)

---

### Task 1: Add `_detect_scene_scale()` helper function

**Files:**
- Modify: `trellis2_api.py` (add new function after line 192, before `load_glb_parts`)
- Create: `tests/test_glb_transforms.py`

- [ ] **Step 1: Write the test file with scale detection tests**

Create `tests/test_glb_transforms.py`:

```python
"""Tests for GLB transform sanitization logic."""
import numpy as np
import trimesh
import pytest


def _make_scene(parts_config):
    """Helper: create a Scene from a list of (extents, transform_4x4) tuples."""
    scene = trimesh.Scene()
    for i, (extents, tf) in enumerate(parts_config):
        mesh = trimesh.creation.box(extents=extents)
        scene.add_geometry(mesh, node_name=f"part_{i}",
                           geom_name=f"geom_{i}", transform=tf)
    return scene


def _tf_translate(tx, ty, tz):
    tf = np.eye(4)
    tf[:3, 3] = [tx, ty, tz]
    return tf


def _tf_scale_translate(sx, sy, sz, tx, ty, tz):
    tf = np.eye(4)
    tf[0, 0], tf[1, 1], tf[2, 2] = sx, sy, sz
    tf[:3, 3] = [tx, ty, tz]
    return tf


def _tf_rotate_z_and_scale(angle_deg, scale, tx=0, ty=0, tz=0):
    a = np.radians(angle_deg)
    tf = np.eye(4)
    tf[:3, :3] = np.array([
        [np.cos(a), -np.sin(a), 0],
        [np.sin(a),  np.cos(a), 0],
        [0,          0,         1],
    ]) * scale
    tf[:3, 3] = [tx, ty, tz]
    return tf


# -- import the function under test (added in Step 3) --
# We'll use a local import pattern so tests can run standalone
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestDetectSceneScale:
    """Tests for _detect_scene_scale()."""

    def test_identity_transforms_return_1(self):
        """No scale in transforms → scale = 1.0."""
        from trellis2_api import _detect_scene_scale
        scene = _make_scene([
            ([2, 2, 2], _tf_translate(10, 0, 0)),
            ([1, 3, 1], _tf_translate(20, 0, 0)),
        ])
        assert _detect_scene_scale(scene) == pytest.approx(1.0, abs=0.01)

    def test_uniform_scale_detected(self):
        """All nodes have same large scale → detected correctly."""
        from trellis2_api import _detect_scene_scale
        scene = _make_scene([
            ([2, 2, 2], _tf_scale_translate(1000, 1000, 1000, 5000, 0, 0)),
            ([1, 3, 1], _tf_scale_translate(1000, 1000, 1000, 8000, 0, 0)),
        ])
        assert _detect_scene_scale(scene) == pytest.approx(1000.0, rel=0.01)

    def test_rotation_only_returns_1(self):
        """Pure rotation (no scale) → scale = 1.0."""
        from trellis2_api import _detect_scene_scale
        scene = _make_scene([
            ([2, 2, 2], _tf_rotate_z_and_scale(45, 1.0, tx=10)),
            ([1, 3, 1], _tf_rotate_z_and_scale(90, 1.0, tx=20)),
        ])
        assert _detect_scene_scale(scene) == pytest.approx(1.0, abs=0.01)

    def test_rotation_plus_scale(self):
        """Rotation with uniform scale → scale detected."""
        from trellis2_api import _detect_scene_scale
        scene = _make_scene([
            ([2, 2, 2], _tf_rotate_z_and_scale(45, 500.0, tx=10000)),
            ([1, 3, 1], _tf_rotate_z_and_scale(90, 500.0, tx=20000)),
        ])
        assert _detect_scene_scale(scene) == pytest.approx(500.0, rel=0.01)

    def test_single_mesh_with_scale(self):
        """Single mesh node with scale → detected."""
        from trellis2_api import _detect_scene_scale
        scene = _make_scene([
            ([3, 5, 3], _tf_scale_translate(56000, 56000, 56000, 100, 50, 0)),
        ])
        assert _detect_scene_scale(scene) == pytest.approx(56000.0, rel=0.01)

    def test_empty_scene_returns_1(self):
        """Scene with no mesh geometry → 1.0."""
        from trellis2_api import _detect_scene_scale
        scene = trimesh.Scene()
        assert _detect_scene_scale(scene) == pytest.approx(1.0)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/between2058/Documents/code/TRELLIS.2 && python -m pytest tests/test_glb_transforms.py::TestDetectSceneScale -v 2>&1 | head -30`

Expected: FAIL with `ImportError: cannot import name '_detect_scene_scale'`

- [ ] **Step 3: Implement `_detect_scene_scale()`**

Add this function in `trellis2_api.py` at line 192 (before `load_glb_parts`), inside the `# Multi-part GLB helpers` section:

```python
def _detect_scene_scale(scene):
    """Detect embedded scale factor in a Scene's node transforms.

    Many 3D tools embed coordinate-system conversion (unit scale, axis
    rotation) in a root/parent transform. This propagates into each node's
    world transform as a scale factor, making world-space vertices orders of
    magnitude larger than the local geometry.

    Returns the median per-node scale. If all transforms are ~identity or
    pure rotation+translation, returns 1.0.
    """
    scales = []
    for node_name in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph[node_name]
        geom = scene.geometry[geom_name]
        if not isinstance(geom, _trimesh.Trimesh) or len(geom.faces) == 0:
            continue
        M = transform[:3, :3]
        # Scale = geometric mean of column norms (rotation-invariant)
        sx = np.linalg.norm(M[:, 0])
        sy = np.linalg.norm(M[:, 1])
        sz = np.linalg.norm(M[:, 2])
        node_scale = (sx * sy * sz) ** (1.0 / 3.0)
        if node_scale > 1e-6:
            scales.append(node_scale)
    if not scales:
        return 1.0
    return float(np.median(scales))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/between2058/Documents/code/TRELLIS.2 && python -m pytest tests/test_glb_transforms.py::TestDetectSceneScale -v`

Expected: All 6 tests PASS

- [ ] **Step 5: Commit**

```bash
git add trellis2_api.py tests/test_glb_transforms.py
git commit -m "feat: add _detect_scene_scale() to detect hidden scale in GLB transforms"
```

---

### Task 2: Modify `load_glb_parts()` to strip scene scale

**Files:**
- Modify: `trellis2_api.py:193-272` (`load_glb_parts` function)
- Modify: `tests/test_glb_transforms.py` (add tests)

- [ ] **Step 1: Write tests for scale-stripped load_glb_parts**

Append to `tests/test_glb_transforms.py`:

```python
import io


def _scene_to_glb_bytes(scene):
    """Export scene to in-memory GLB bytes."""
    return scene.export(file_type="glb")


def _glb_bytes_to_file(data, tmp_path, name="test.glb"):
    """Write GLB bytes to a temp file, return path."""
    p = tmp_path / name
    p.write_bytes(data)
    return str(p)


class TestLoadGlbParts:
    """Tests for load_glb_parts with transform sanitization."""

    def test_no_scale_preserves_coords(self, tmp_path):
        """Parts without scale: world coords preserved as-is."""
        from trellis2_api import load_glb_parts
        scene = _make_scene([
            ([2, 2, 2], _tf_translate(10, 0, 0)),
            ([1, 3, 1], _tf_translate(20, 5, 0)),
        ])
        path = _glb_bytes_to_file(_scene_to_glb_bytes(scene), tmp_path)
        parts, merged, is_mp = load_glb_parts(path)
        assert is_mp is True
        assert len(parts) == 2
        # Bounds should be at original world positions (no scale to strip)
        assert merged.bounds[0][0] == pytest.approx(9.0, abs=0.1)
        assert merged.bounds[1][0] == pytest.approx(20.5, abs=0.1)

    def test_large_scale_stripped(self, tmp_path):
        """Parts with 1000x scale: output coords at local geometry scale."""
        from trellis2_api import load_glb_parts
        S = 1000.0
        scene = _make_scene([
            ([2, 2, 2], _tf_scale_translate(S, S, S, S * 10, 0, 0)),
            ([1, 3, 1], _tf_scale_translate(S, S, S, S * 20, S * 5, 0)),
        ])
        path = _glb_bytes_to_file(_scene_to_glb_bytes(scene), tmp_path)
        parts, merged, is_mp = load_glb_parts(path)
        assert is_mp is True
        # After scale stripping, bounds should be at ~local scale
        bbox_range = merged.bounds[1] - merged.bounds[0]
        assert bbox_range.max() < 100  # NOT at 1000x scale

    def test_single_mesh_with_scale_stripped(self, tmp_path):
        """Single mesh + scale: scale still stripped from merged_ref."""
        from trellis2_api import load_glb_parts
        S = 56000.0
        scene = _make_scene([
            ([3, 5, 3], _tf_scale_translate(S, S, S, S * 2, S * 1, 0)),
        ])
        path = _glb_bytes_to_file(_scene_to_glb_bytes(scene), tmp_path)
        parts, merged, is_mp = load_glb_parts(path)
        assert is_mp is False
        # merged should be at local geometry scale, not 56000x
        bbox_range = merged.bounds[1] - merged.bounds[0]
        assert bbox_range.max() < 100

    def test_raw_trimesh_unchanged(self, tmp_path):
        """A plain .glb with a single Trimesh (no Scene): returned as-is."""
        from trellis2_api import load_glb_parts
        mesh = trimesh.creation.box(extents=[2, 3, 4])
        mesh.vertices += [10, 5, 0]
        path = _glb_bytes_to_file(mesh.export(file_type="glb"), tmp_path)
        parts, merged, is_mp = load_glb_parts(path)
        assert is_mp is False
        assert merged.bounds[1][0] == pytest.approx(11.0, abs=0.1)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/between2058/Documents/code/TRELLIS.2 && python -m pytest tests/test_glb_transforms.py::TestLoadGlbParts -v 2>&1 | head -30`

Expected: `test_large_scale_stripped` and `test_single_mesh_with_scale_stripped` FAIL (bbox_range still at 1000x / 56000x scale)

- [ ] **Step 3: Modify `load_glb_parts()` to strip scene scale**

Replace the entire `load_glb_parts` function in `trellis2_api.py` with:

```python
def load_glb_parts(path: str):
    """Load GLB and return (parts, merged_mesh, is_multipart).

    Handles:
    - Scene-level scale in transforms (detected and stripped)
    - Non-mesh nodes (cameras, lights) filtered out
    - Single vs multi-part detection
    """
    loaded = _trimesh.load(path, process=False)

    if isinstance(loaded, _trimesh.Trimesh):
        return [loaded], loaded, False

    if not isinstance(loaded, _trimesh.Scene):
        raise ValueError(f"Unexpected type from trimesh.load: {type(loaded)}")

    # Detect and log scene-level scale from transforms
    scene_scale = _detect_scene_scale(loaded)
    has_scale = scene_scale > 2.0
    if has_scale:
        logger.info(f"Detected scene-level scale: {scene_scale:.4f} — will strip")

    # Ground truth: force='mesh' correctly handles ALL transform structures
    merged_ref = _trimesh.load(path, force='mesh', process=False)
    ref_bbox = merged_ref.bounds
    logger.info(f"force='mesh' reference: {len(merged_ref.vertices)} verts, "
                f"bbox_range={ref_bbox[1] - ref_bbox[0]}")

    # Strip scene scale from merged_ref
    if has_scale:
        merged_ref.vertices = merged_ref.vertices / scene_scale

    # Extract mesh parts with world transforms (skip non-mesh nodes)
    node_meshes = {}
    for node_name in loaded.graph.nodes_geometry:
        transform, geom_name = loaded.graph[node_name]
        geom = loaded.geometry[geom_name]
        if not isinstance(geom, _trimesh.Trimesh) or len(geom.faces) == 0:
            continue

        M = transform[:3, :3]
        sx = np.linalg.norm(M[:, 0])
        sy = np.linalg.norm(M[:, 1])
        sz = np.linalg.norm(M[:, 2])
        is_identity = np.allclose(transform, np.eye(4), atol=1e-6)
        logger.debug(f"  Node '{node_name}': scale=({sx:.4f}, {sy:.4f}, {sz:.4f}), "
                     f"translation={transform[:3, 3].tolist()}, identity={is_identity}")

        mesh = geom.copy().apply_transform(transform)
        if has_scale:
            mesh.vertices = mesh.vertices / scene_scale
        node_meshes.setdefault(node_name, []).append(mesh)

    if not node_meshes:
        return [merged_ref], merged_ref, False

    parts = []
    for meshes in node_meshes.values():
        part = meshes[0] if len(meshes) == 1 else _trimesh.util.concatenate(meshes)
        if len(part.faces) > 0:
            parts.append(part)

    if len(parts) <= 1:
        return [merged_ref], merged_ref, False

    # Verify: concatenated parts should match reference bounding box
    concat = _trimesh.util.concatenate(parts)
    concat_bbox = concat.bounds
    ref_bbox_now = merged_ref.bounds  # after scale stripping
    bbox_match = np.allclose(ref_bbox_now, concat_bbox, atol=0.01)
    logger.info(f"Extracted {len(parts)} parts, concat {len(concat.vertices)} verts, "
                f"bbox_range={concat_bbox[1] - concat_bbox[0]}, "
                f"match_ref={bbox_match}")

    if not bbox_match:
        logger.warning(
            f"Part extraction bbox mismatch! "
            f"ref={ref_bbox_now.tolist()} vs ours={concat_bbox.tolist()}. "
            f"Retrying with scene.dump()..."
        )
        dumped = loaded.dump(concatenate=False)
        parts = [m for m in dumped
                 if isinstance(m, _trimesh.Trimesh) and len(m.faces) > 0]
        if has_scale:
            for p in parts:
                p.vertices = p.vertices / scene_scale
        if len(parts) <= 1:
            return [merged_ref], merged_ref, False
        concat2 = _trimesh.util.concatenate(parts)
        bbox_match2 = np.allclose(ref_bbox_now, concat2.bounds, atol=0.01)
        logger.info(f"scene.dump() gave {len(parts)} parts, match_ref={bbox_match2}")
        if not bbox_match2:
            logger.warning("Still mismatched — falling back to single mesh")
            return [merged_ref], merged_ref, False

    return parts, merged_ref, True
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/between2058/Documents/code/TRELLIS.2 && python -m pytest tests/test_glb_transforms.py -v`

Expected: All tests PASS (both TestDetectSceneScale and TestLoadGlbParts)

- [ ] **Step 5: Commit**

```bash
git add trellis2_api.py tests/test_glb_transforms.py
git commit -m "fix: strip scene-level scale from GLB transforms in load_glb_parts"
```

---

### Task 3: Fix single-mesh denormalize and `_split_and_assemble` fallback

**Files:**
- Modify: `trellis2_api.py:359-394` (`_split_and_assemble` fallback)
- Modify: `trellis2_api.py:683-738` (`/texture` endpoint)
- Modify: `trellis2_api.py:741-814` (`/texture-multiview` endpoint)
- Modify: `tests/test_glb_transforms.py` (add tests)

- [ ] **Step 1: Write test for denormalize helper**

Append to `tests/test_glb_transforms.py`:

```python
class TestDenormalizeMesh:
    """Tests for _denormalize_mesh() — restores pipeline output to original coords."""

    def test_round_trip(self):
        """normalize → denormalize should recover original bounds."""
        from trellis2_api import _compute_normalization, _denormalize_mesh
        mesh = trimesh.creation.box(extents=[4, 6, 2])
        mesh.vertices += [100, 50, 0]
        original_bounds = mesh.bounds.copy()

        center, scale = _compute_normalization(mesh)

        # Simulate what pipeline does: normalize
        norm_verts = (mesh.vertices - center) * scale
        assert norm_verts.min() >= -0.5 - 1e-6
        assert norm_verts.max() <= 0.5 + 1e-6

        # Simulate pipeline output (axis swaps cancel, verts in normalized space)
        fake_output = trimesh.Trimesh(vertices=norm_verts, faces=mesh.faces, process=False)
        restored = _denormalize_mesh(fake_output, center, scale)

        np.testing.assert_allclose(restored.bounds, original_bounds, atol=0.01)

    def test_offset_mesh(self):
        """Mesh far from origin: denormalize restores position."""
        from trellis2_api import _compute_normalization, _denormalize_mesh
        mesh = trimesh.creation.box(extents=[2, 2, 2])
        mesh.vertices += [500, 300, 100]

        center, scale = _compute_normalization(mesh)
        norm_verts = (mesh.vertices - center) * scale
        fake_output = trimesh.Trimesh(vertices=norm_verts, faces=mesh.faces, process=False)
        restored = _denormalize_mesh(fake_output, center, scale)

        expected_center = np.array([500, 300, 100])
        actual_center = (restored.bounds[0] + restored.bounds[1]) / 2
        np.testing.assert_allclose(actual_center, expected_center, atol=0.01)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/between2058/Documents/code/TRELLIS.2 && python -m pytest tests/test_glb_transforms.py::TestDenormalizeMesh -v 2>&1 | head -20`

Expected: FAIL with `ImportError: cannot import name '_compute_normalization'`

- [ ] **Step 3: Add `_compute_normalization()` and `_denormalize_mesh()` helpers**

Add these functions in `trellis2_api.py`, in the `# Multi-part GLB helpers` section (after `_detect_scene_scale`, before `load_glb_parts`):

```python
def _compute_normalization(mesh):
    """Compute the center and scale that preprocess_mesh will use.

    Returns (center, scale) matching the pipeline's preprocess_mesh logic,
    so callers can reverse the normalization after pipeline.run().
    """
    v = mesh.vertices
    vmin, vmax = v.min(axis=0), v.max(axis=0)
    center = (vmin + vmax) / 2
    scale = 0.99999 / (vmax - vmin).max()
    return center, scale


def _denormalize_mesh(mesh, center, scale):
    """Reverse the pipeline's normalization: restore original coordinates.

    After pipeline.run(), output vertices are at (orig - center) * scale
    (axis swaps from preprocess/postprocess cancel out). This restores them.
    Returns the mesh (modified in-place).
    """
    mesh.vertices = mesh.vertices / scale + center
    return mesh
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/between2058/Documents/code/TRELLIS.2 && python -m pytest tests/test_glb_transforms.py::TestDenormalizeMesh -v`

Expected: All 2 tests PASS

- [ ] **Step 5: Fix `_split_and_assemble` fallback path**

In `trellis2_api.py`, modify the `_split_and_assemble` function. Change the fallback from:

```python
    if result_parts is None:
        logger.warning("Split failed — returning single textured mesh")
        return textured
```

To:

```python
    if result_parts is None:
        logger.warning("Split failed — returning denormalized single mesh as fallback")
        return _denormalize_mesh(textured, center, scale)
```

- [ ] **Step 6: Fix `/texture` endpoint — add denormalize for single-mesh path**

In `trellis2_api.py`, modify the `_run()` closure inside `texture_mesh()` (the `/texture` endpoint). Change:

```python
            def _run():
                out_path = os.path.join(req_dir, "output.glb")
                if is_multipart:
                    result = texture_multipart(
                        tex_pipeline, parts, merged, image,
                        seed=seed, resolution=resolution, texture_size=texture_size,
                    )
                else:
                    result = tex_pipeline.run(
                        merged, image, seed=seed,
                        resolution=resolution, texture_size=texture_size,
                    )
                result.export(out_path)
                tex_map = save_texture_maps(result, req_dir)
                return out_path, tex_map
```

To:

```python
            def _run():
                out_path = os.path.join(req_dir, "output.glb")
                if is_multipart:
                    result = texture_multipart(
                        tex_pipeline, parts, merged, image,
                        seed=seed, resolution=resolution, texture_size=texture_size,
                    )
                else:
                    center, scale = _compute_normalization(merged)
                    result = tex_pipeline.run(
                        merged, image, seed=seed,
                        resolution=resolution, texture_size=texture_size,
                    )
                    _denormalize_mesh(result, center, scale)
                result.export(out_path)
                tex_map = save_texture_maps(result, req_dir)
                return out_path, tex_map
```

- [ ] **Step 7: Fix `/texture-multiview` endpoint — same denormalize**

In `trellis2_api.py`, modify the `_run()` closure inside `texture_mesh_multiview()` (the `/texture-multiview` endpoint). Change:

```python
            def _run():
                out_path = os.path.join(req_dir, "output.glb")
                if is_multipart:
                    result = texture_multipart_multiview(
                        tex_pipeline, parts, merged,
                        front_image=front_img, back_image=back_img,
                        left_image=left_img, right_image=right_img,
                        seed=seed, resolution=resolution, texture_size=texture_size,
                        front_axis=front_axis, blend_temperature=blend_temperature,
                    )
                else:
                    result = tex_pipeline.run_multiview(
                        merged, front_image=front_img, back_image=back_img,
                        left_image=left_img, right_image=right_img,
                        seed=seed, resolution=resolution, texture_size=texture_size,
                        front_axis=front_axis, blend_temperature=blend_temperature,
                    )
                result.export(out_path)
                tex_map = save_texture_maps(result, req_dir)
                return out_path, tex_map
```

To:

```python
            def _run():
                out_path = os.path.join(req_dir, "output.glb")
                if is_multipart:
                    result = texture_multipart_multiview(
                        tex_pipeline, parts, merged,
                        front_image=front_img, back_image=back_img,
                        left_image=left_img, right_image=right_img,
                        seed=seed, resolution=resolution, texture_size=texture_size,
                        front_axis=front_axis, blend_temperature=blend_temperature,
                    )
                else:
                    center, scale = _compute_normalization(merged)
                    result = tex_pipeline.run_multiview(
                        merged, front_image=front_img, back_image=back_img,
                        left_image=left_img, right_image=right_img,
                        seed=seed, resolution=resolution, texture_size=texture_size,
                        front_axis=front_axis, blend_temperature=blend_temperature,
                    )
                    _denormalize_mesh(result, center, scale)
                result.export(out_path)
                tex_map = save_texture_maps(result, req_dir)
                return out_path, tex_map
```

- [ ] **Step 8: Run all tests**

Run: `cd /Users/between2058/Documents/code/TRELLIS.2 && python -m pytest tests/test_glb_transforms.py -v`

Expected: All tests PASS

- [ ] **Step 9: Commit**

```bash
git add trellis2_api.py tests/test_glb_transforms.py
git commit -m "fix: add denormalize for single-mesh path and _split_and_assemble fallback"
```

---

### Task 4: Refactor `texture_multipart` to use shared helpers

**Files:**
- Modify: `trellis2_api.py:397-440` (`texture_multipart` and `texture_multipart_multiview`)

Now that `_compute_normalization` exists, refactor the multipart functions to use it instead of duplicating the center/scale logic.

- [ ] **Step 1: Refactor `texture_multipart`**

Change `texture_multipart` from:

```python
def texture_multipart(pipe, parts, merged, image, seed=42,
                      resolution=1024, texture_size=2048):
    """Texture multi-part GLB: merge → run pipeline once → split."""
    logger.info(f"Multipart texture: {len(parts)} parts, "
                f"merged={len(merged.faces)} faces")

    v = merged.vertices
    vmin, vmax = v.min(axis=0), v.max(axis=0)
    center = (vmin + vmax) / 2
    scale = 0.99999 / (vmax - vmin).max()

    textured = pipe.run(merged, image, seed=seed,
                        resolution=resolution, texture_size=texture_size)
    logger.info(f"Pipeline output: {len(textured.faces)} faces, "
                f"{len(textured.vertices)} verts")

    return _split_and_assemble(textured, parts, center, scale)
```

To:

```python
def texture_multipart(pipe, parts, merged, image, seed=42,
                      resolution=1024, texture_size=2048):
    """Texture multi-part GLB: merge → run pipeline once → split."""
    logger.info(f"Multipart texture: {len(parts)} parts, "
                f"merged={len(merged.faces)} faces")

    center, scale = _compute_normalization(merged)

    textured = pipe.run(merged, image, seed=seed,
                        resolution=resolution, texture_size=texture_size)
    logger.info(f"Pipeline output: {len(textured.faces)} faces, "
                f"{len(textured.vertices)} verts")

    return _split_and_assemble(textured, parts, center, scale)
```

- [ ] **Step 2: Refactor `texture_multipart_multiview`**

Change `texture_multipart_multiview` from:

```python
def texture_multipart_multiview(pipe, parts, merged,
                                front_image, back_image=None,
                                left_image=None, right_image=None,
                                seed=42, resolution=1024, texture_size=2048,
                                front_axis='z', blend_temperature=2.0):
    """Multi-view version of texture_multipart."""
    logger.info(f"Multipart texture (multiview): {len(parts)} parts, "
                f"merged={len(merged.faces)} faces")

    v = merged.vertices
    vmin, vmax = v.min(axis=0), v.max(axis=0)
    center = (vmin + vmax) / 2
    scale = 0.99999 / (vmax - vmin).max()

    textured = pipe.run_multiview(
        merged, front_image=front_image, back_image=back_image,
        left_image=left_image, right_image=right_image,
        seed=seed, resolution=resolution, texture_size=texture_size,
        front_axis=front_axis, blend_temperature=blend_temperature,
    )
    logger.info(f"Pipeline output: {len(textured.faces)} faces, "
                f"{len(textured.vertices)} verts")

    return _split_and_assemble(textured, parts, center, scale)
```

To:

```python
def texture_multipart_multiview(pipe, parts, merged,
                                front_image, back_image=None,
                                left_image=None, right_image=None,
                                seed=42, resolution=1024, texture_size=2048,
                                front_axis='z', blend_temperature=2.0):
    """Multi-view version of texture_multipart."""
    logger.info(f"Multipart texture (multiview): {len(parts)} parts, "
                f"merged={len(merged.faces)} faces")

    center, scale = _compute_normalization(merged)

    textured = pipe.run_multiview(
        merged, front_image=front_image, back_image=back_image,
        left_image=left_image, right_image=right_image,
        seed=seed, resolution=resolution, texture_size=texture_size,
        front_axis=front_axis, blend_temperature=blend_temperature,
    )
    logger.info(f"Pipeline output: {len(textured.faces)} faces, "
                f"{len(textured.vertices)} verts")

    return _split_and_assemble(textured, parts, center, scale)
```

- [ ] **Step 3: Run all tests**

Run: `cd /Users/between2058/Documents/code/TRELLIS.2 && python -m pytest tests/test_glb_transforms.py -v`

Expected: All tests PASS (refactor should not change behavior)

- [ ] **Step 4: Commit**

```bash
git add trellis2_api.py
git commit -m "refactor: use _compute_normalization in texture_multipart functions"
```

---

### Task 5: Manual integration test

**Files:** None (manual verification)

- [ ] **Step 1: Test single mesh GLB (bug #1)**

Send a single-mesh .glb (no multi-part) to `/texture`. Verify:
- Output GLB has the same bounding box size as input
- Output GLB is positioned at the same location as input (not at origin)

- [ ] **Step 2: Test multi-part GLB with hidden scale (bug #2)**

Send the problematic house .glb (the one that previously showed bbox_range ~280K) to `/texture`. Verify:
- Log shows `Detected scene-level scale: XXXXX — will strip`
- Output bbox_range is at meter scale (single digits), not 280K
- Output parts preserve relative positions and sizes

- [ ] **Step 3: Test GLB with camera (bug #3)**

Send a .glb containing 1 mesh + 1 camera to `/texture`. Verify:
- Output GLB has correct size (not normalized to [-0.5, 0.5])
- Output GLB is at the original position

- [ ] **Step 4: Test normal multi-part GLB (regression check)**

Send a known-working multi-part .glb to `/texture`. Verify:
- Log shows scale ≈ 1.0 (no stripping)
- Output is identical to previous behavior
- All parts are textured and correctly positioned

- [ ] **Step 5: Test Blender re-exported GLB (regression check)**

Send a Blender re-exported .glb to `/texture`. Verify:
- Same result as before the fix (should already work, confirm no regression)
