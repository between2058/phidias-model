"""Compare two GLB files to understand structural differences.

Usage:
    python debug_glb_compare.py original.glb blender_reexport.glb
"""
import sys
import numpy as np
import trimesh


def dump_glb(path, label):
    print(f"\n{'='*70}")
    print(f"  {label}: {path}")
    print(f"{'='*70}")

    loaded = trimesh.load(path, process=False)
    print(f"Type: {type(loaded).__name__}")

    if isinstance(loaded, trimesh.Trimesh):
        v = loaded.vertices
        print(f"  Single Trimesh: {len(v)} verts, {len(loaded.faces)} faces")
        print(f"  Bounds: {loaded.bounds.tolist()}")
        print(f"  Extent: {(loaded.bounds[1] - loaded.bounds[0]).tolist()}")
        print(f"  Center: {((loaded.bounds[0] + loaded.bounds[1]) / 2).tolist()}")
        return

    if not isinstance(loaded, trimesh.Scene):
        print(f"  Unexpected type!")
        return

    print(f"Geometry count: {len(loaded.geometry)}")
    print(f"Graph nodes_geometry: {len(loaded.graph.nodes_geometry)}")
    print(f"Base frame: {loaded.graph.base_frame}")

    # Force='mesh' reference
    merged = trimesh.load(path, force='mesh', process=False)
    extent = merged.bounds[1] - merged.bounds[0]
    print(f"\nforce='mesh': {len(merged.vertices)} verts, {len(merged.faces)} faces")
    print(f"  Bounds: min={merged.bounds[0].tolist()}")
    print(f"          max={merged.bounds[1].tolist()}")
    print(f"  Extent: {extent.tolist()}")
    print(f"  Max extent: {extent.max():.4f}")

    # Per-node details
    print(f"\n--- Per-node details ---")
    for node_name in loaded.graph.nodes_geometry:
        transform, geom_name = loaded.graph[node_name]
        geom = loaded.geometry[geom_name]
        if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
            print(f"\n  [{node_name}] (skipped: not Trimesh or empty)")
            continue

        # Transform decomposition
        M = transform[:3, :3]
        T = transform[:3, 3]
        sx = np.linalg.norm(M[:, 0])
        sy = np.linalg.norm(M[:, 1])
        sz = np.linalg.norm(M[:, 2])
        is_identity = np.allclose(transform, np.eye(4), atol=1e-6)

        # Local geometry info
        local_extent = geom.bounds[1] - geom.bounds[0]
        local_center = (geom.bounds[0] + geom.bounds[1]) / 2

        # World geometry info
        world = geom.copy().apply_transform(transform)
        world_extent = world.bounds[1] - world.bounds[0]
        world_center = (world.bounds[0] + world.bounds[1]) / 2

        print(f"\n  [{node_name}] → geom='{geom_name}'")
        print(f"    Verts: {len(geom.vertices)}, Faces: {len(geom.faces)}")
        print(f"    Transform identity: {is_identity}")
        print(f"    Transform scale:    ({sx:.6f}, {sy:.6f}, {sz:.6f})")
        print(f"    Transform translate: {T.tolist()}")
        print(f"    LOCAL  bounds min: {geom.bounds[0].tolist()}")
        print(f"    LOCAL  bounds max: {geom.bounds[1].tolist()}")
        print(f"    LOCAL  extent:     {local_extent.tolist()}")
        print(f"    LOCAL  center:     {local_center.tolist()}")
        print(f"    WORLD  bounds min: {world.bounds[0].tolist()}")
        print(f"    WORLD  bounds max: {world.bounds[1].tolist()}")
        print(f"    WORLD  extent:     {world_extent.tolist()}")
        print(f"    WORLD  center:     {world_center.tolist()}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python debug_glb_compare.py file1.glb [file2.glb]")
        sys.exit(1)

    for i, path in enumerate(sys.argv[1:], 1):
        label = "File A (original)" if i == 1 else "File B (Blender re-export)"
        dump_glb(path, label)

    if len(sys.argv) == 3:
        print(f"\n{'='*70}")
        print(f"  COMPARISON SUMMARY")
        print(f"{'='*70}")
        m1 = trimesh.load(sys.argv[1], force='mesh', process=False)
        m2 = trimesh.load(sys.argv[2], force='mesh', process=False)
        e1 = (m1.bounds[1] - m1.bounds[0]).max()
        e2 = (m2.bounds[1] - m2.bounds[0]).max()
        print(f"  File A max extent: {e1:.4f}")
        print(f"  File B max extent: {e2:.4f}")
        if e2 > 1e-6:
            print(f"  Ratio A/B: {e1/e2:.4f}")
        c1 = (m1.bounds[0] + m1.bounds[1]) / 2
        c2 = (m2.bounds[0] + m2.bounds[1]) / 2
        print(f"  File A center: {c1.tolist()}")
        print(f"  File B center: {c2.tolist()}")
