# Articulation Service — Replace Hand-Rolled Material Pipeline with Blender Headless

**Date**: 2026-04-14
**Status**: Approved for implementation planning
**Supersedes (in part)**: `2026-04-14-articulation-service-backend-swap-design.md` — the GLB→USD conversion logic is redirected to Blender; physics injection stays.

## Problem

The hand-rolled GLB→USD material pipeline (`glb_parser.py` + `usd_builder.py`'s
shader graph + texture extraction) keeps breaking on new GLB variants. Recent
failure modes hit in this session:

- TRELLIS.2 GLBs use `EXT_texture_webp` — `_extract_material_from_gltf` only
  checked top-level `source`, silently dropped all textures.
- WebP textures aren't decodable by USD renderers — added a transcoding step.
- Only base-color texture was wired; metallic-roughness, normal, occlusion, and
  emissive were extracted but never connected — added full PBR wiring.
- Even with full PBR wired, the result still renders wrong in Blender (model
  appears black where the reference GLB has a textured gold/white PBR look).

Each new output produces a new class of edge case to debug. Meanwhile `Blender`
handles all of these correctly out of the box because its glTF importer and USD
exporter have been hardened by ~15 years of contributor work.

## Decision

Delegate GLB→USD conversion (including material graph, texture transcoding,
colorspace handling, UV flipping, KHR extensions) to `Blender 4.2 LTS` running
headless in a subprocess. Keep the articulation/physics injection layer as-is —
that's the value-add this service provides on top of what Blender does natively.

Rejected alternatives:

- **Continue debugging the hand-rolled pipeline.** Whack-a-mole against every
  GLB producer (TRELLIS.1, TRELLIS.2, MeshGen, whatever comes next). Cost per
  bug is going up; each fix risks regression in previously-working cases.
- **Use Blender for every endpoint including `/parse-glb`.** Blender cold start
  is 3–5 s — unacceptable latency for the frontend's parts-list population.
  `/parse-glb` and `/debug-glb` stay on trimesh; only `/export-*` uses Blender.
- **Blender as a separate microservice.** Keeping everything in one service
  container is simpler to deploy, simpler to reason about, and avoids a network
  hop. The size cost (+~700 MB) is acceptable.

## Architecture

```
GLB upload
   ├── /parse-glb, /debug-glb   ──→  trimesh (glb_parser.py, unchanged)
   │
   └── /export-usda, /export-usdz:
         │
         ├─[1] blender_converter.convert_glb_to_usd()
         │       → subprocess: blender --background --factory-startup
         │         --python blender_scripts/convert_glb_to_usd.py -- <args>
         │       ← USD file (+ texture sidecar) on disk
         │       ← JSON with {gltf_node_name → usd_prim_path} mapping
         │
         ├─[2] Usd.Stage.Open(usd_path)
         │       + usd_builder.add_physics_scene(stage)
         │       + _resolve_part_paths(stage, articulation.parts, mapping)
         │
         ├─[3] physics_injector.inject_physics(stage, articulation, part_paths)
         │       (unchanged: ArticulationRootAPI / RigidBodyAPI / CollisionAPI /
         │        Revolute/Prismatic/Fixed Joint prims)
         │
         ├─[4] usd_builder.save_stage(stage)
         │
         └─[5] if output_format == "usdz":
                   usdz_packager.create_usdz(...)   (unchanged)
```

## Components

### New: `app/services/blender_converter.py`

Single public function. Everything else is private.

```python
def convert_glb_to_usd(
    glb_path: Path,
    output_usd_path: Path,
    model_name: str = "robot",
    timeout_sec: int = 120,
) -> dict:
    """
    Run Blender headless to convert a GLB to USD.

    Returns:
        {
            "prim_paths": {gltf_node_name: usd_prim_path, ...},
            "mesh_prims": [usd_prim_path, ...],  # in Blender import order
        }

    Raises:
        RuntimeError if the subprocess fails, times out, or doesn't produce
        the result marker on stdout.
    """
```

Implementation shape:
- Runs `subprocess.run(["blender", "--background", "--factory-startup",
  "--python", SCRIPT, "--", "--glb", ..., "--out", ..., "--model-name", ...])`
- Captures stdout + stderr; parses the `BLENDER_CONVERT_RESULT: <json>` line
  from stdout for the return value
- On non-zero exit, raises `RuntimeError` with a tail of stderr included
- Logs stdout/stderr to the service logger at INFO/ERROR levels respectively

### New: `blender_scripts/convert_glb_to_usd.py`

Runs inside Blender's Python. Not importable from the service's Python
environment.

Responsibilities:
1. Parse argv (after `--`): `--glb <path>`, `--out <path>`, `--model-name <name>`
2. Clear the default scene (`bpy.ops.wm.read_factory_settings(use_empty=True)`)
3. Import the GLB (`bpy.ops.import_scene.gltf(filepath=glb_path)`)
4. Record each imported object's name (= glTF node name per importer
   convention) and predict its USD prim path
5. Export USD (`bpy.ops.wm.usd_export(filepath=out, export_materials=True,
   export_textures=True, ...)`) — see exporter flags section
6. Print `BLENDER_CONVERT_RESULT: <json-one-line>` on stdout for the caller

The script must NEVER be invoked by the service Python directly — only through
`blender --python ...`.

### Modified: `app/services/usd_builder.py`

Slim down to just the physics-scene helper and the save wrapper. Delete
`create_stage`, `create_material`, `bind_material_to_prim`, `add_mesh_prim`,
`build_from_parts`. The file ends up ~80 lines.

`_sanitize_prim_name` stays in `usd_builder.py` and is reused by
`_resolve_part_paths` for matching.

### Modified: `app/api/routes.py`

`_do_export` is rewritten to call `blender_converter` instead of walking
trimesh + building USD by hand. New helper: `_resolve_part_paths(stage,
articulation_parts, prim_paths_map) -> Dict[str, str]`.

Matching strategy:
1. For each `part` in articulation, look up `prim_paths_map[part.id]` or
   `prim_paths_map[part.name]` or `prim_paths_map[_sanitize_prim_name(...)]`.
2. If any part didn't match by name, fall back to positional matching: zip
   `articulation.parts` with the list of Mesh prims in the stage, in order.
   Log how many matched by name vs by position.
3. If positional matching also fails (count mismatch), raise
   `HTTPException(500, ...)` with a diagnostic listing prim paths and part IDs.

Texture handling in `_do_export`: unchanged conceptually. Blender's USD exporter
writes textures relative to the USDA file. `usdz_packager.create_usdz` uses
`UsdUtils.CreateNewARKitUsdzPackage`, which auto-discovers the texture asset
references via USD's resolver. No explicit texture copy loop needed — all the
texture-mapping/copy logic currently in `_do_export` is deleted.

### Modified: `Dockerfile`

Add a stage (or inline commands) to install Blender 4.2 LTS:

```dockerfile
RUN apt-get update && apt-get install -y --no-install-recommends \
    libxrender1 libxi6 libxkbcommon0 libxxf86vm1 libsm6 libxfixes3 libglu1-mesa \
    xz-utils curl \
 && curl -L "https://download.blender.org/release/Blender4.2/blender-4.2.4-linux-x64.tar.xz" -o /tmp/blender.tar.xz \
 && tar -xf /tmp/blender.tar.xz -C /opt \
 && ln -s /opt/blender-4.2.4-linux-x64/blender /usr/local/bin/blender \
 && rm /tmp/blender.tar.xz \
 && rm -rf /var/lib/apt/lists/*
```

`COPY blender_scripts/ /app/blender_scripts/` added next to the existing
`COPY app/` and `COPY scripts/`.

### Unchanged

- `app/services/glb_parser.py` — still used by `/parse-glb` and `/debug-glb`
- `app/services/physics_injector.py` — interface stays
  `inject_physics(stage, articulation_data, part_paths)`
- `app/services/usdz_packager.py` — `UsdUtils.CreateNewARKitUsdzPackage`
  continues to handle the pack step
- `app/main.py` — no changes
- `app/models/schemas.py` — no changes
- Phidias frontend — no changes

## Data flow

```
POST /api/export-usdz
  file: multipart GLB upload
  articulation: JSON { model_name, parts:[...], joints:[...] }
       ↓
  _save_and_export  (unchanged: writes GLB to UPLOAD_DIR, parses JSON)
       ↓
  _do_export:
       ├── blender_converter.convert_glb_to_usd(glb_path, usd_path, model_name)
       │       ↓ subprocess
       │   blender_scripts/convert_glb_to_usd.py
       │       → reads GLB, exports USD + textures
       │       → stdout: "BLENDER_CONVERT_RESULT: {...}"
       │       ↑ result dict
       ├── Usd.Stage.Open(usd_path)
       ├── usd_builder.add_physics_scene(stage)
       ├── _resolve_part_paths(stage, parts, result.prim_paths) → part_paths
       ├── physics_injector.inject_physics(stage, articulation, part_paths)
       ├── usd_builder.save_stage(stage)
       └── usdz_packager.create_usdz(usd_path, output=usdz_path)
       ↓
  ExportResponse { success, filename, download_url }
```

## Naming & prim path matching

Blender's glTF importer names objects after the glTF node's `name` field
(falling back to mesh name, then `"Object"` + index). When there are duplicate
names, Blender suffixes `.001`, `.002`. The USD exporter then writes prims
using those Blender names (replacing illegal characters with `_`).

Our service's frontend obtains `part.id` from `/parse-glb`, which is generated
by `glb_parser.parse_glb` via trimesh. Trimesh uses the same glTF node name
fundamentally, but resolves duplicates by appending `_0`, `_1`, etc.

Matching expectations:
- **Common case**: glTF has unique node names → both Blender and trimesh
  preserve them, match is 1:1 by name.
- **Duplicate-name case**: Blender's `.001` vs trimesh's `_0` disagree.
  Positional fallback kicks in.
- **Node has no name**: both fall back to mesh name or geometry index;
  positional match is the reliable path.

The matching helper emits an INFO log like:
`resolved 5/5 parts by name, 0/5 by position` — makes it trivial to spot
mismatches during QA.

## Testing

Manual (in the test machine, not CI for this iteration):

1. `/api/health` returns 200.
2. `/api/parse-glb` with BoomBox still works (trimesh path unchanged).
3. `/api/export-usdz` with:
   - TRELLIS.1 GLB (the previously-working case) — should still work.
   - TRELLIS.2 GLB (the failing case) — materials now render correctly in
     Blender and in Isaac Sim.
4. `diagnose_usdz.py` on both outputs:
   - Meshes have `primvars:st` and a bound Material.
   - Materials have a full shader graph (baseColorTexture, metallicRoughnessTexture,
     normalTexture, etc. as applicable to that GLB).
5. Isaac Sim loads the USDZ and the articulation joints function.

Not testing automatically because (a) Blender requires a container and heavy
base assets, (b) visual QA is the real test, (c) the components being replaced
(`usd_builder`'s material logic) are the ones we want to stop maintaining —
investing in tests for them is counterproductive.

## Error handling

- Blender subprocess exits non-zero → `HTTPException(500, "Blender conversion
  failed: <stderr tail>")`. Full stderr is logged.
- Blender subprocess times out → `HTTPException(504, "Blender conversion
  exceeded 120s timeout")`. Subprocess killed.
- `BLENDER_CONVERT_RESULT:` marker not present on stdout →
  `HTTPException(500, "Blender script did not report a result")`. stdout/stderr
  logged.
- `Usd.Stage.Open` returns None → `HTTPException(500, "Failed to open
  Blender-produced USD at <path>")`.
- `_resolve_part_paths` can't match all parts → `HTTPException(500,
  "Part ID mismatch: parts <ids> not found among <prim_paths>")`.

## Risks

1. **Prim-path matching fragility** — described in the Naming section. Mitigate
   with the positional fallback plus clear logging.

2. **Blender version drift** — pinning `blender-4.2.4-linux-x64.tar.xz` avoids
   silent changes. When upgrading, regression-test against the same GLBs used
   for this rollout.

3. **Image size +~700 MB** — acceptable for a server-deployed service. If later
   there's a hard constraint (edge device, etc.), a two-stage Docker build can
   strip Blender's non-USD-export modules, but YAGNI for now.

4. **Blender cold start (3–5 s per `/export-*` call)** — adds per-request
   latency. The service already takes longer than that for a moderately-sized
   GLB (mesh parsing + USDZ packaging). If needed, a future optimization is to
   keep a Blender daemon alive with a named-pipe protocol, but YAGNI.

5. **glTF importer quirks** — Blender's glTF importer occasionally reorders or
   drops degenerate primitives. If a GLB produces a different prim count in
   Blender vs trimesh, positional matching breaks silently. The logging ("5/5
   by name") makes this visible during QA.

## Deletions (part of this work)

- `app/services/usd_builder.py`: delete `create_stage`, `create_material`,
  `bind_material_to_prim`, `add_mesh_prim`, `build_from_parts`. Keep
  `add_physics_scene`, `save_stage`, `_sanitize_prim_name`.
- `app/api/routes.py::_do_export`: delete all texture-mapping and texture-copy
  logic; delete the `build_from_parts` call; replace with the 6-step flow
  shown above.

## Acceptance criteria

- Container with Blender 4.2.4 builds successfully.
- `/api/health` returns 200 unchanged.
- `/api/parse-glb` with BoomBox returns the same shape as before.
- `/api/export-usdz` with the TRELLIS.2 GLB that currently produces a dark
  USDZ now produces a USDZ visually equivalent to opening the source GLB in
  Blender — specifically, gold + white + blue PBR rendering visible in
  Blender and Isaac Sim.
- `/api/export-usdz` with the TRELLIS.1 GLB that currently works continues to
  work; no regression.
- Image size stays under 2 GB.
- Per-request latency for `/api/export-usdz` under 30 s for a typical mesh
  (< 100k vertices).

## Not in scope

- Changing the frontend or the external API surface.
- Pre-warming a persistent Blender daemon.
- Re-parsing the GLB after Blender conversion to support finer part-ID mapping.
- Supporting Blender versions other than 4.2 LTS.
- Moving physics-schema decisions (density, friction, joint limits) anywhere
  — `physics_injector.py` stays as-is.
- Emitting progress events during the Blender subprocess run.
