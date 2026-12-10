"""District-scale stress test: many placed buildings in one Blender scene.

    python -m pba.stress --n 200 --distinct 20
    python -m pba.stress --n 500 --distinct 500     # worst case: no shared meshes

Samples `distinct` random buildings, places `n` instances of them on a jittered
grid with random rotations, renders an aerial and a top-down view, and prints
build and render times. Use it to see how far your machine scales before M1.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

from .blender_runner import BlenderRunner, render_scene
from .spec import sample_spec


def layout(n: int, distinct: int, seed: int, spacing: float | None = None):
    rng = random.Random(seed)
    meshes = {f"type{k:03d}": sample_spec(rng) for k in range(distinct)}
    def footprint(s):
        xs = [v for m in s.masses for v in (m.x - m.width / 2, m.x + m.width / 2)]
        ys = [v for m in s.masses for v in (m.y - m.depth / 2, m.y + m.depth / 2)]
        return math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    spacing = spacing or max(footprint(s) for s in meshes.values()) + 6.0   # rotation-safe gap
    cols = math.ceil(math.sqrt(n))
    keys = list(meshes)
    instances = []
    for k in range(n):
        r, c = divmod(k, cols)
        instances.append((keys[k % len(keys)], {
            "x": round((c - (cols - 1) / 2) * spacing + rng.uniform(-1.5, 1.5), 2),
            "y": round((r - (cols - 1) / 2) * spacing + rng.uniform(-1.5, 1.5), 2),
            "rotation_deg": round(rng.uniform(-180, 180), 1),
        }))
    return meshes, instances, spacing


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=200, help="number of buildings in the scene")
    p.add_argument("--distinct", type=int, default=20, help="number of different building designs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--workspace", default="workspace")
    args = p.parse_args()
    meshes, instances, spacing = layout(args.n, min(args.distinct, args.n), args.seed)
    t0 = time.time()
    res = render_scene(BlenderRunner(Path(args.workspace)), meshes, instances, views=("aerial", "top"),
                       resolution=args.resolution, run_id=f"stress_{args.n}_{args.distinct}")
    s = res.stats
    print(f"{s['instances']} buildings ({s['unique_meshes']} distinct meshes), {s['faces_in_scene']:,} faces, "
          f"{s['materials']} materials, extent {s['extent_m'][0]} x {s['extent_m'][1]} m (grid spacing {spacing:.0f} m)")
    print(f"Blender: build {s['build_seconds']} s, render {s['render_seconds']} s; "
          f"total with startup {time.time() - t0:.1f} s ({s['blender_version']})")
    for view, path in res.renders.items():
        print(f"   {view}: {path}")


if __name__ == "__main__":
    main()
