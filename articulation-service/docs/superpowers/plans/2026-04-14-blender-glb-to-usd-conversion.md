# Blender-based GLB→USD Conversion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the hand-rolled GLB→USD material pipeline with Blender 4.2 LTS running headless in a subprocess; keep physics injection for articulation.

**Architecture:** A new `blender_converter.py` service shells out to `blender --background --factory-startup --python blender_scripts/convert_glb_to_usd.py` for every `/export-*` request. The Blender script imports the GLB, exports a USD with full material/texture graph, and prints a JSON mapping of glTF node names to USD prim paths. The Python service then opens the produced USD, adds a Z-up PhysicsScene, resolves articulation parts to prim paths (name match + positional fallback), injects physics schemas, and optionally packages to USDZ. `/parse-glb` and `/debug-glb` remain on trimesh for latency.

**Tech Stack:** Python 3.10, FastAPI, Blender 4.2.4 LTS (headless), USD `usd-core` ≥24.8, trimesh (unchanged path only).

**Reference spec:** `docs/superpowers/specs/2026-04-14-blender-glb-to-usd-conversion-design.md`

**Context pre-conditions:**
- Current branch `feat/backend-swap-to-editor`, latest commit `8d2eed0` (this spec).
- Image builds and starts; latest commit on the code side is `a3a7bb9` (full PBR wiring).
- The failing symptom motivating this work: TRELLIS.2 GLBs produce an
  almost-black USDZ in Blender even after five fix iterations of the
  hand-rolled pipeline.

---

## Task 1: Dockerfile — install Blender 4.2.4 and COPY blender_scripts/

Install Blender headless into the existing container image and reserve a
directory for the Blender scripts. The scripts themselves arrive in Task 2.

**Files:**
- Modify: `Dockerfile`

- [ ] **Step 1: Add Blender install block**

Edit `Dockerfile`. Between the existing `pip install` block (line 30) and the
existing `COPY app/` (line 33), insert a new block that pulls Blender 4.2.4
LTS from the official distribution and symlinks the binary:

Old (lines 27-35):

```dockerfile
WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY app/     /app/app/
COPY scripts/ /app/scripts/
```

New:

```dockerfile
WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install Blender 4.2.4 LTS headless for GLB→USD conversion.
# Need X11 / OpenGL shim libs even in --background mode (Blender probes
# these at startup before it knows we don't need a display).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libxrender1 libxi6 libxkbcommon0 libxxf86vm1 libsm6 libxfixes3 libglu1-mesa \
        xz-utils curl \
 && curl -L "https://download.blender.org/release/Blender4.2/blender-4.2.4-linux-x64.tar.xz" -o /tmp/blender.tar.xz \
 && tar -xf /tmp/blender.tar.xz -C /opt \
 && ln -s /opt/blender-4.2.4-linux-x64/blender /usr/local/bin/blender \
 && rm /tmp/blender.tar.xz \
 && apt-get purge -y xz-utils curl \
 && apt-get autoremove -y \
 && rm -rf /var/lib/apt/lists/*

# Copy application source
COPY app/             /app/app/
COPY scripts/         /app/scripts/
COPY blender_scripts/ /app/blender_scripts/
```

Note: `xz-utils` and `curl` are removed after install to keep image size down
a bit; they're only needed at build time.

- [ ] **Step 2: Verify Dockerfile syntax**

Run: `docker compose config`
Expected: prints the effective compose config without errors. (If `docker`
isn't available locally, skip — the next test-machine rebuild will catch a
syntax error.)

- [ ] **Step 3: Commit**

```bash
git add Dockerfile
git commit -m "chore: install Blender 4.2.4 LTS headless in container

Adds the Blender binary plus its X/GL shim library dependencies
(libxrender1 / libxi6 / libxkbcommon0 / libxxf86vm1 / libsm6 /
libxfixes3 / libglu1-mesa). Blender probes these at startup even
with --background, so headless-only container runs need them.

COPYs a blender_scripts/ directory alongside app/ and scripts/;
the actual script lands in the next commit.

Adds ~700MB to the image, bringing total to ~1.2GB. Acceptable for a
server-deployed service.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>"
```

Note: the image can't actually be built yet without `blender_scripts/`
existing as a directory — the `COPY` will fail. That's fine; Task 2 creates it
before anyone rebuilds.

---

## Task 2: Create `blender_scripts/convert_glb_to_usd.py`

The script that runs inside Blender's bundled Python. Imports the GLB, exports
USD with materials and textures, emits a JSON mapping of object names to USD
prim paths.

**Files:**
- Create: `blender_scripts/convert_glb_to_usd.py`

- [ ] **Step 1: Create the directory and the script**

```bash
mkdir -p blender_scripts
```

Write `blender_scripts/convert_glb_to_usd.py`:

```python
"""
Blender headless script: GLB -> USD conversion.

Runs inside Blender's bundled Python via:
    blender --background --factory-startup \
        --python blender_scripts/convert_glb_to_usd.py -- \
        --glb <glb_path> --out <usd_path> --model-name <name>

Emits a single line on stdout when successful:
    BLENDER_CONVERT_RESULT: {"prim_paths": {...}, "mesh_prims": [...]}

Any other stdout/stderr is informational and captured by the caller.
"""

import argparse
import json
import sys
from pathlib import Path


RESULT_MARKER = "BLENDER_CONVERT_RESULT: "


def parse_args():
    """Parse arguments after the `--` separator that Blender passes through."""
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--glb", required=True, help="Path to input .glb file")
    parser.add_argument("--out", required=True, help="Path to output .usda/.usdc file")
    parser.add_argument("--model-name", default="robot", help="Name of the top-level group")
    return parser.parse_args(argv)


def clear_scene():
    """Empty the scene of any factory default objects."""
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_glb(glb_path: str):
    """Import a GLB into the current Blender scene."""
    import bpy
    bpy.ops.import_scene.gltf(filepath=glb_path)


def export_usd(out_path: str):
    """Export the current scene to USD with materials, textures, and UVs."""
    import bpy
    # Make sure output directory exists
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.usd_export(
        filepath=out_path,
        # Geometry
        export_uvmaps=True,
        export_normals=True,
        export_mesh_colors=False,
        # Materials + textures — the reason we're here
        export_materials=True,
        export_textures=True,
        # Scene scope
        selected_objects_only=False,
        visible_objects_only=False,
        # No animation needed for static articulated models
        export_animation=False,
        # Keep default Z-up (matches Isaac Sim)
        # Blender 4.2 default root is "/root"; leave as default
    )


def collect_prim_paths(usd_path: str) -> dict:
    """
    Open the exported USD and return {object_name: xform_prim_path}
    for every Mesh's parent Xform.

    Uses Blender's bundled pxr so we don't depend on the caller having
    usd-core; the mapping is derived from the actual USD contents rather
    than predicted from Blender names.
    """
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(usd_path)
    if stage is None:
        return {"prim_paths": {}, "mesh_prims": []}

    prim_paths = {}
    mesh_prims = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        parent = prim.GetParent()
        # The Xform that wraps the mesh is the "part" we'll attach physics to.
        part_prim = parent if parent and parent.IsA(UsdGeom.Xform) else prim
        part_path = str(part_prim.GetPath())
        # Use the parent Xform's name (= Blender object name = glTF node name
        # for simple cases) as the match key.
        key = part_prim.GetName()
        prim_paths.setdefault(key, part_path)
        mesh_prims.append(part_path)
    # Deduplicate mesh_prims preserving order
    seen = set()
    mesh_prims = [p for p in mesh_prims if not (p in seen or seen.add(p))]
    return {"prim_paths": prim_paths, "mesh_prims": mesh_prims}


def main():
    args = parse_args()
    glb_path = Path(args.glb).resolve()
    out_path = Path(args.out).resolve()
    if not glb_path.exists():
        print(f"ERROR: GLB not found: {glb_path}", file=sys.stderr)
        sys.exit(2)

    clear_scene()
    import_glb(str(glb_path))
    export_usd(str(out_path))

    if not out_path.exists():
        print(f"ERROR: Blender did not produce {out_path}", file=sys.stderr)
        sys.exit(3)

    result = collect_prim_paths(str(out_path))
    result["model_name"] = args.model_name
    print(f"{RESULT_MARKER}{json.dumps(result)}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Syntax check (host Python, will not actually run bpy)**

Run: `python -c "import ast; ast.parse(open('blender_scripts/convert_glb_to_usd.py').read()); print('OK')"`
Expected: `OK`.

(`python -m py_compile` will fail on this file because it tries to resolve
`bpy` at import time via its frozen-module heuristic. `ast.parse` is enough to
catch syntax errors without executing imports.)

- [ ] **Step 3: Commit**

```bash
git add blender_scripts/convert_glb_to_usd.py
git commit -m "feat: add Blender headless script for GLB->USD conversion

Runs inside Blender's bundled Python. Imports a GLB with the native
glTF importer (which handles WebP, EXT_texture_webp, full PBR, UV
orientation, and all the edge cases the hand-rolled pipeline kept
missing), exports USD with export_materials=True and
export_textures=True, then walks the resulting USD with Blender's
bundled pxr to emit a {object_name: prim_path} mapping on stdout
via the BLENDER_CONVERT_RESULT marker.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>"
```

---

## Task 3: Create `app/services/blender_converter.py`

Python-side wrapper. Invokes the Blender subprocess, captures stdout/stderr,
parses the result marker, raises clear errors on any failure mode.

**Files:**
- Create: `app/services/blender_converter.py`

- [ ] **Step 1: Write the wrapper**

Create `app/services/blender_converter.py`:

```python
"""
Blender headless subprocess wrapper for GLB->USD conversion.

Public surface:
    BlenderConversionError  - raised on subprocess failure / parse failure
    convert_glb_to_usd()    - run Blender and return the parsed result dict
"""

import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


RESULT_MARKER = "BLENDER_CONVERT_RESULT: "
DEFAULT_TIMEOUT_SEC = 120

# Script path: resolved relative to this file so it works in both the Docker
# layout (/app/blender_scripts/) and local dev (repo_root/blender_scripts/).
_SCRIPT_PATH = (
    Path(__file__).resolve().parent.parent.parent / "blender_scripts" / "convert_glb_to_usd.py"
)


class BlenderConversionError(RuntimeError):
    """Raised when the Blender subprocess fails or produces unusable output."""


def _blender_binary() -> str:
    """Return the path to the blender executable. Prefer $BLENDER_BIN if set."""
    import os
    env_override = os.environ.get("BLENDER_BIN")
    if env_override:
        return env_override
    found = shutil.which("blender")
    if found:
        return found
    raise BlenderConversionError(
        "blender binary not found on PATH; install Blender or set $BLENDER_BIN"
    )


def convert_glb_to_usd(
    glb_path: Path,
    output_usd_path: Path,
    model_name: str = "robot",
    timeout_sec: int = DEFAULT_TIMEOUT_SEC,
) -> Dict[str, Any]:
    """
    Run Blender headless to convert a GLB to USD.

    Args:
        glb_path:         Path to the source .glb file.
        output_usd_path:  Where Blender should write the USD. If ending in
                          .usda, Blender writes text ASCII; .usdc for binary.
        model_name:       Forwarded to the Blender script for labelling.
        timeout_sec:      Subprocess timeout in seconds.

    Returns:
        {
            "prim_paths": {object_name: xform_prim_path, ...},
            "mesh_prims": [xform_prim_path, ...],
            "model_name": str,
        }

    Raises:
        BlenderConversionError on any failure (non-zero exit, timeout,
        missing result marker, malformed JSON in the marker).
    """
    if not _SCRIPT_PATH.exists():
        raise BlenderConversionError(f"convert_glb_to_usd.py not found at {_SCRIPT_PATH}")

    cmd = [
        _blender_binary(),
        "--background",
        "--factory-startup",
        "--python", str(_SCRIPT_PATH),
        "--",
        "--glb", str(glb_path),
        "--out", str(output_usd_path),
        "--model-name", model_name,
    ]

    logger.info(f"Invoking Blender: {' '.join(cmd)}")
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired as e:
        raise BlenderConversionError(
            f"Blender subprocess timed out after {timeout_sec}s"
        ) from e

    # Log Blender's own chatter at debug level — there's a lot of it.
    if proc.stdout:
        logger.debug(f"Blender stdout:\n{proc.stdout}")
    if proc.stderr:
        # Blender writes informational messages to stderr too; log at info.
        logger.info(f"Blender stderr:\n{proc.stderr}")

    if proc.returncode != 0:
        stderr_tail = "\n".join(proc.stderr.splitlines()[-20:])
        raise BlenderConversionError(
            f"Blender exited with code {proc.returncode}. "
            f"stderr tail:\n{stderr_tail}"
        )

    # Find the result marker line.
    for line in proc.stdout.splitlines():
        if not line.startswith(RESULT_MARKER):
            continue
        payload = line[len(RESULT_MARKER):]
        try:
            return json.loads(payload)
        except json.JSONDecodeError as e:
            raise BlenderConversionError(
                f"Blender emitted malformed JSON in result marker: {e}. "
                f"Raw payload: {payload!r}"
            ) from e

    stdout_tail = "\n".join(proc.stdout.splitlines()[-20:])
    raise BlenderConversionError(
        "Blender script did not emit BLENDER_CONVERT_RESULT marker. "
        f"stdout tail:\n{stdout_tail}"
    )
```

- [ ] **Step 2: Syntax check**

Run: `python -m py_compile app/services/blender_converter.py`
Expected: no output.

- [ ] **Step 3: Commit**

```bash
git add app/services/blender_converter.py
git commit -m "feat: add blender_converter subprocess wrapper

Thin wrapper over the Blender headless invocation. Handles:
- Locating the blender binary ($BLENDER_BIN env override, then PATH)
- Locating the blender_scripts/convert_glb_to_usd.py script
- Timeout enforcement (default 120s)
- Parsing the BLENDER_CONVERT_RESULT: <json> marker from stdout
- Surfacing subprocess failures as BlenderConversionError with
  stderr/stdout tails for actionable error messages

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>"
```

---

## Task 4: Prep `usd_builder.py` — rename `_sanitize_prim_name` to `sanitize_prim_name`

`_do_export` will need to call this helper from outside the class for prim
path matching. Rename to drop the leading underscore (indicating public).
Keep it at the module level as a re-export too, so callers don't need a
`USDBuilder` instance.

**Files:**
- Modify: `app/services/usd_builder.py`

- [ ] **Step 1: Rename the method**

Find the method (around line 530 in editor's file) and rename:

Old:
```python
    def _sanitize_prim_name(self, name: str) -> str:
```

New:
```python
    def sanitize_prim_name(self, name: str) -> str:
```

- [ ] **Step 2: Update all internal callers**

```bash
grep -n "_sanitize_prim_name" app/services/usd_builder.py
```

Each match (still inside `usd_builder.py`) must become `sanitize_prim_name`
— use Edit with `replace_all=True` on the string `self._sanitize_prim_name(`
→ `self.sanitize_prim_name(`.

- [ ] **Step 3: Add a module-level re-export**

At the bottom of `app/services/usd_builder.py`, above the singleton line,
add:

```python
def sanitize_prim_name(name: str) -> str:
    """Module-level alias for USDBuilder.sanitize_prim_name, for callers
    that only need the helper and don't want to instantiate a builder."""
    return usd_builder.sanitize_prim_name(name)
```

Note: the singleton `usd_builder = USDBuilder()` must already be defined
before this helper (it is — the singleton is at the file's bottom in the
current layout).

- [ ] **Step 4: Syntax + no-regression grep**

```bash
python -m py_compile app/services/usd_builder.py
grep -n "_sanitize_prim_name" app/services/usd_builder.py  # expect 0 hits
grep -n "sanitize_prim_name"  app/services/usd_builder.py  # expect at least 3 (method, internal callers, re-export)
```

Expected: py_compile passes, first grep empty, second grep ≥3 matches.

- [ ] **Step 5: Commit**

```bash
git add app/services/usd_builder.py
git commit -m "refactor: make sanitize_prim_name public in usd_builder

Drops the leading underscore. _do_export in routes.py (next task) needs
to call this helper during part-prim path matching. Adds a module-level
re-export so external callers don't need a USDBuilder instance.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>"
```

---

## Task 5: Rewrite `_do_export` in `routes.py` to use Blender

This is the largest code change. `_do_export` stops walking trimesh and
building USD by hand. It calls `blender_converter.convert_glb_to_usd`,
opens the resulting stage, injects physics, and optionally packages to USDZ.

**Files:**
- Modify: `app/api/routes.py`

- [ ] **Step 1: Add new imports**

At the top of `app/api/routes.py`, alongside the existing
`from app.services.*` imports, add:

```python
from typing import Dict, List
from pxr import Usd, UsdGeom

from app.services import blender_converter
from app.services.blender_converter import BlenderConversionError
```

(The other `from app.services.*` imports are already present; `Usd` /
`UsdGeom` are probably not — add them.)

- [ ] **Step 2: Replace the entire `_do_export` function body**

Locate `async def _do_export(` in `app/api/routes.py` (currently large —
~200 lines including the editor-ported body, texture mapping, copy loop,
and USDZ packaging). Replace the entire function from its signature down to
its `raise HTTPException` tail with:

```python
async def _do_export(
    glb_path: Path,
    glb_filename: str,
    articulation: ArticulationData,
    output_format: str,
) -> ExportResponse:
    """
    Export pipeline: Blender-based GLB->USD conversion, then physics injection.

    Blender handles the entire material/texture/UV pipeline (glb_parser's
    material extraction and usd_builder's shader graph are no longer used
    for export — they remain for /parse-glb and /debug-glb only).
    """
    base_name = articulation.model_name or "robot"
    unique_id = str(uuid.uuid4())[:8]

    if output_format == "usdz":
        output_filename = f"{base_name}_{unique_id}.usdz"
    else:
        output_filename = f"{base_name}_{unique_id}.usda"

    # Blender always writes a .usda first; if the request was USDZ we pack
    # afterwards.
    usda_filename = output_filename.replace(".usdz", ".usda")
    usda_path = OUTPUT_DIR / usda_filename

    try:
        # 1. Blender: GLB -> USD with full material graph and textures.
        logger.info(f"Invoking Blender to convert {glb_path} -> {usda_path}")
        convert_result = blender_converter.convert_glb_to_usd(
            glb_path=glb_path,
            output_usd_path=usda_path,
            model_name=base_name,
        )
        blender_prim_paths: Dict[str, str] = convert_result.get("prim_paths", {})
        logger.info(f"Blender produced {len(blender_prim_paths)} prim(s): {blender_prim_paths}")

        # 2. Open the produced stage and add the physics scene (Z-up gravity).
        stage = Usd.Stage.Open(str(usda_path))
        if stage is None:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to open Blender-produced USD at {usda_path}",
            )
        usd_builder.add_physics_scene(stage)

        # 3. Resolve articulation part IDs to USD prim paths.
        part_paths = _resolve_part_paths(stage, articulation.parts, blender_prim_paths)

        # 4. Inject articulation/rigidbody/collision schemas + joints.
        physics_injector.inject_physics(
            stage=stage,
            articulation_data=articulation,
            part_paths=part_paths,
        )

        # 5. Save modifications back to disk.
        usd_path = usd_builder.save_stage(stage)

        # 6. Optionally package to USDZ.
        final_output_path = usd_path
        if output_format == "usdz":
            usdz_path = usdz_packager.create_usdz(
                usd_file_path=usd_path,
                output_filename=output_filename,
            )
            # Intermediate .usda (and sidecar textures Blender wrote beside
            # it) are now inside the USDZ archive; remove the intermediates.
            try:
                Path(usd_path).unlink()
            except Exception as cleanup_err:
                logger.warning(f"Failed to remove intermediate .usda: {cleanup_err}")
            final_output_path = usdz_path
            logger.info(f"Exported USDZ: {final_output_path}")
        else:
            logger.info(f"Exported USDA: {final_output_path}")

        download_url = f"/api/download/{Path(final_output_path).name}"
        return ExportResponse(
            success=True,
            message=f"Successfully exported to {Path(final_output_path).name}",
            download_url=download_url,
            filename=Path(final_output_path).name,
            format=output_format,
        )

    except HTTPException:
        raise
    except BlenderConversionError as e:
        logger.error(f"Blender conversion failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Blender conversion failed: {e}",
        )
    except Exception as e:
        logger.error(f"Export failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Export failed: {str(e)}",
        )
```

- [ ] **Step 3: Add the `_resolve_part_paths` helper**

Just below `_do_export` (or wherever module-level helpers live), add:

```python
def _resolve_part_paths(
    stage: Usd.Stage,
    parts: List["Part"],
    blender_prim_paths: Dict[str, str],
) -> Dict[str, str]:
    """
    Map each articulation Part to a USD prim path.

    Strategy:
      1. Try name matching against Blender-reported prim paths, in this order:
         part.id, part.name, sanitize(part.id), sanitize(part.name).
      2. Fall back to positional matching: zip articulation parts with Mesh
         prims in stage-traversal order.
      3. If positional fallback also fails, raise 500 with a diagnostic
         listing both sides.

    Emits an INFO log like
        "resolved 5 parts: 4 by name, 1 by position"
    to make mismatches visible during QA.
    """
    # Enumerate Mesh prims' parent-Xform paths in stage-traversal order.
    mesh_part_paths: List[str] = []
    seen = set()
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        parent = prim.GetParent()
        part_prim = parent if parent and parent.IsA(UsdGeom.Xform) else prim
        path = str(part_prim.GetPath())
        if path in seen:
            continue
        seen.add(path)
        mesh_part_paths.append(path)

    part_paths: Dict[str, str] = {}
    name_matched = 0
    pos_matched = 0

    for i, part in enumerate(parts):
        candidate = (
            blender_prim_paths.get(part.id)
            or blender_prim_paths.get(part.name)
            or blender_prim_paths.get(usd_builder.sanitize_prim_name(part.id))
            or blender_prim_paths.get(usd_builder.sanitize_prim_name(part.name))
        )
        if candidate:
            part_paths[part.id] = candidate
            name_matched += 1
            continue
        if i < len(mesh_part_paths):
            part_paths[part.id] = mesh_part_paths[i]
            pos_matched += 1
            continue
        raise HTTPException(
            status_code=500,
            detail=(
                f"Cannot resolve part {part.id!r} (name={part.name!r}) to a USD prim path. "
                f"Blender reported: {list(blender_prim_paths.keys())}. "
                f"Mesh prims in stage: {mesh_part_paths}."
            ),
        )

    logger.info(
        f"resolved {len(parts)} parts: {name_matched} by name, {pos_matched} by position"
    )
    return part_paths
```

- [ ] **Step 4: Sanity-check that the file still parses and old call sites are gone**

```bash
python -m py_compile app/api/routes.py
grep -n "build_from_parts"                  app/api/routes.py  # expect 0
grep -n "extract_textures"                  app/api/routes.py  # expect 1 (inside /debug-glb handler, do not touch)
grep -n "texture_mapping"                   app/api/routes.py  # expect 0
grep -n "blender_converter.convert_glb_to_usd" app/api/routes.py  # expect 1
grep -n "_resolve_part_paths"               app/api/routes.py  # expect 2 (def + call)
```

Expected: py_compile passes. Grep counts match above.

If the grep for `texture_mapping` returns > 0, the replacement didn't delete
the old hand-rolled texture logic — reapply Step 2 on the remaining block.

If the grep for `extract_textures` returns > 1, there are still callers in
`_do_export` that need removing — only the `/debug-glb` handler further down
the file is allowed to call it.

- [ ] **Step 5: Commit**

```bash
git add app/api/routes.py
git commit -m "feat: _do_export now delegates GLB->USD to Blender

Replaces the hand-rolled mesh_data/texture-extraction/shader-graph
pipeline with a 6-step flow:
  1. blender_converter.convert_glb_to_usd
  2. Usd.Stage.Open + add_physics_scene
  3. _resolve_part_paths (name match + positional fallback)
  4. physics_injector.inject_physics
  5. save_stage
  6. usdz_packager.create_usdz when output_format == 'usdz'

Removes the entire texture-mapping loop that remapped WebP filenames to
PNG and the texture-copy step that shuffled files into place — Blender's
USD exporter resolves all that internally and UsdUtils.CreateNewARKitUsdzPackage
walks the USD asset references to collect files during packaging.

Adds _resolve_part_paths(stage, parts, blender_prim_paths) that logs
name-vs-positional match counts for visibility during QA.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>"
```

---

## Task 6: Delete dead code in `usd_builder.py`

After Task 5, nothing calls `create_stage`, `create_material`,
`bind_material_to_prim`, `add_mesh_prim`, or `build_from_parts`. The file
shrinks to just `add_physics_scene`, `save_stage`, `sanitize_prim_name`, and
the module-level re-export.

**Files:**
- Modify: `app/services/usd_builder.py`

- [ ] **Step 1: Confirm no external callers of the to-be-deleted methods**

```bash
grep -rn "build_from_parts\|create_material\|bind_material_to_prim\|add_mesh_prim\|\.create_stage(" \
    app/ blender_scripts/ scripts/ 2>&1 | grep -v "^app/services/usd_builder.py:"
```
Expected: no output. (If any match shows up, pause and investigate — a
subsequent task might still need the method. Do not delete in that case.)

- [ ] **Step 2: Rewrite `usd_builder.py` to just the kept surface**

Overwrite `app/services/usd_builder.py` with this trimmed version:

```python
"""
USD Builder (trimmed).

After migration to the Blender-based GLB->USD conversion pipeline
(see docs/superpowers/specs/2026-04-14-blender-glb-to-usd-conversion-design.md),
the only parts of this module still used are the physics-scene helper and
save-stage helper. Material / shader / mesh-prim authoring moved to Blender.
"""

import logging
from pathlib import Path
from typing import Any, Optional

from pxr import Usd, UsdGeom, UsdPhysics, Gf

logger = logging.getLogger(__name__)


class USDBuilder:
    """
    USD stage helpers used alongside Blender-produced stages.

    After GLB->USD conversion is delegated to Blender, this class handles:
      - Adding a PhysicsScene prim with Isaac Sim Z-up gravity
      - Saving the modified stage
      - Sanitizing names for prim paths
    """

    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def add_physics_scene(self, stage: Usd.Stage) -> str:
        """
        Add a PhysicsScene prim under the default prim with Isaac Sim Z-up gravity.

        Returns the path to the PhysicsScene.
        """
        root_prim = stage.GetDefaultPrim()
        if not root_prim or not root_prim.IsValid():
            # Some Blender exports don't set a default prim; fall back to the
            # first top-level prim on the stage.
            for prim in stage.GetPseudoRoot().GetChildren():
                root_prim = prim
                break
        if not root_prim or not root_prim.IsValid():
            raise RuntimeError("Stage has no default prim and no top-level prim")

        scene_path = root_prim.GetPath().AppendChild("PhysicsScene")
        physics_scene = UsdPhysics.Scene.Define(stage, scene_path)
        physics_scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        physics_scene.CreateGravityMagnitudeAttr(9.81)
        logger.info(f"Added PhysicsScene at {scene_path}")
        return str(scene_path)

    def save_stage(self, stage: Usd.Stage) -> str:
        """Flush the stage's root layer to disk and return the absolute path."""
        stage.GetRootLayer().Save()
        filepath = stage.GetRootLayer().realPath
        logger.info(f"Saved USD stage: {filepath}")
        return filepath

    def sanitize_prim_name(self, name: str) -> str:
        """
        Sanitize a name for use as a USD prim name.

        USD prim names must start with a letter or underscore and contain only
        letters, numbers, and underscores.
        """
        sanitized = ''.join(c if c.isalnum() or c == '_' else '_' for c in name)
        if sanitized and sanitized[0].isdigit():
            sanitized = '_' + sanitized
        if not sanitized:
            sanitized = '_unnamed'
        while '__' in sanitized:
            sanitized = sanitized.replace('__', '_')
        return sanitized


# Singleton instance
usd_builder = USDBuilder()


def sanitize_prim_name(name: str) -> str:
    """Module-level alias — callers that don't want a USDBuilder instance."""
    return usd_builder.sanitize_prim_name(name)
```

- [ ] **Step 3: Syntax check**

Run: `python -m py_compile app/services/usd_builder.py`
Expected: no output.

- [ ] **Step 4: Grep to confirm nothing outside uses the deleted methods**

```bash
grep -rn "create_stage\|create_material\|bind_material_to_prim\|add_mesh_prim\|build_from_parts" app/ blender_scripts/ scripts/
```
Expected: no output (all five dead names are now gone from the repo, modulo
this file itself — which shouldn't contain them anymore either).

- [ ] **Step 5: Commit**

```bash
git add app/services/usd_builder.py
git commit -m "chore: delete dead code in usd_builder.py

Blender handles material / shader / mesh-prim authoring now. This
module shrinks to:
- add_physics_scene:  the one USD-side thing Blender doesn't write
- save_stage:         root-layer flush
- sanitize_prim_name: still used by _resolve_part_paths

File goes from ~600 lines to ~80. The texture regression we were
chasing for weeks originated inside create_material's shader graph
— deleting that surface means future GLB variants won't break us in
the same way.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>"
```

---

## Task 7: Smoke test on the test machine

All previous tasks are code-only; they compile but are unverified end-to-end.
This task is the manual acceptance check. It's presented as a checklist of
commands the operator runs and what to observe — it does not produce a commit
of its own unless a bug is found and fixed.

**Files:**
- None to modify (documentation-only task). Any fixes from failures create
  their own follow-up commits.

- [ ] **Step 1: Rebuild the image on the test machine**

```bash
git pull
docker compose down
docker compose build --no-cache articulation   # Blender install is slow first time
docker compose up -d
docker compose logs --tail 50 articulation
```

Expected: container starts; logs show the usual "USD libraries loaded",
"Trimesh version: 4.0.8", "Uvicorn running on http://0.0.0.0:52071". First
build takes ~5–8 minutes (Blender download is ~300MB).

- [ ] **Step 2: Confirm Blender is callable inside the container**

```bash
docker compose exec articulation blender --version
```
Expected: `Blender 4.2.4 LTS` or similar, exit 0.

- [ ] **Step 3: /api/health sanity**

```bash
curl -sSf http://localhost:52071/api/health
```
Expected: 200, JSON with a healthy status.

- [ ] **Step 4: /api/parse-glb still works (trimesh path unchanged)**

```bash
curl -sS -X POST -F "file=@/path/to/any.glb" \
    http://localhost:52071/api/parse-glb | python -m json.tool | head -40
```
Expected: `success: true`, a `parts` list with reasonable counts.

- [ ] **Step 5: /api/export-usdz with TRELLIS.1 GLB (regression check)**

Use the TRELLIS.1 GLB that previously worked. Generate an articulation JSON
using the helper in Task 12 of the earlier backend-swap plan (or any
previously-used script). POST to `/api/export-usdz`, download the USDZ,
inspect:

```bash
docker compose exec articulation \
    python /app/scripts/diagnose_usdz.py /app/outputs/<name>.usdz
```
Expected: upAxis Z, each Mesh has `primvars:st` and a bound Material,
Material graph has `baseColorTexture` (and possibly MR / normal / emissive
depending on the source). Archive listing shows `.usdc` + PNG(s).

Open the USDZ in Blender. Expected: materials render exactly as the source
GLB does.

- [ ] **Step 6: /api/export-usdz with TRELLIS.2 GLB (the acceptance case)**

Same as Step 5 but with the TRELLIS.2 GLB that was producing black output.
Expected: the USDZ now renders the gold + white + blue PBR look visible in
the source GLB. diagnose_usdz.py should show a shader graph equivalent in
completeness to what Blender emits.

- [ ] **Step 7: /api/debug-glb works on TRELLIS.2 GLB**

```bash
curl -sS -X POST -F "file=@/path/to/trellis2.glb" \
    http://localhost:52071/api/debug-glb | python -m json.tool
```
Expected: the diagnostic (based on trimesh) still reports on the source
GLB's materials / images / mesh primitives. This endpoint is independent of
the Blender path; it should be unchanged.

- [ ] **Step 8: Post results**

If every step passes, this work is done. Proceed to:
```bash
git checkout main
git merge --ff-only feat/backend-swap-to-editor
git push origin main
```
(or open a PR, per team convention).

If any step fails, gather:
- Step that failed
- Output of `docker compose logs --tail 200 articulation`
- `diagnose_usdz.py` output on the USDZ (if the export produced one)
- The .usdz itself if the visual doesn't match expectations

and return those to the controller for triage.

---

## Self-review

**Spec coverage:** Each requirement in the spec has a corresponding task:
- Install Blender → Task 1
- Blender script → Task 2
- Python wrapper → Task 3
- Public `sanitize_prim_name` → Task 4
- New `_do_export` + `_resolve_part_paths` → Task 5
- Delete dead `usd_builder` code → Task 6
- Acceptance tests → Task 7

**Placeholder scan:** No "TBD" / "TODO" / "similar to" / implicit steps.
Every code block is complete and the grep expectations have concrete
expected counts.

**Type consistency:**
- `convert_glb_to_usd(glb_path, output_usd_path, model_name, timeout_sec)` is
  used consistently between Task 3 (definition) and Task 5 (call).
- Returned dict keys `prim_paths`, `mesh_prims`, `model_name` are what the
  Blender script emits in Task 2 and what the wrapper in Task 5 reads.
- `sanitize_prim_name` is renamed in Task 4 and used in Task 5 via
  `usd_builder.sanitize_prim_name(...)`.
- `_resolve_part_paths(stage, parts, blender_prim_paths)` signature is
  consistent between definition in Task 5 Step 3 and the call in Task 5
  Step 2.
