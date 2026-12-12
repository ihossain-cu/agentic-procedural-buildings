"""Create a synthetic benchmark: random buildings with known ground-truth specs.

    python -m eval.make_targets --n 20 --seed 0

Writes eval/targets/tNNN_front.png, tNNN_three_quarter.png, tNNN_spec.json and layouts.json,
cycling through the layout types (single, L, T, U, podium_tower, setback) so they are balanced.
`--layouts house,townhouse_row,strip_mall,plaza_mall` makes a benchmark of the building types instead, and
`--layouts rotunda,pavilion,courtyard,chamfered_block,corner_tower,chapel` one of shaped buildings (pba.shaped).
Because the true parameters are known, the agent's recovered spec can be scored
exactly (inverse procedural modelling).
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

from pba.blender_runner import BlenderRunner, scratch_workspace
import json

from pba.spec import LAYOUTS, sample_spec
from pba.shaped import SHAPED_LAYOUTS
from pba.typologies import TYPOLOGIES


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="eval/targets")
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--layouts", default=",".join(LAYOUTS), help=f"comma-separated subset of {LAYOUTS}, building types {TYPOLOGIES} or shaped kinds {SHAPED_LAYOUTS}")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    runner = BlenderRunner(scratch_workspace())
    kinds = args.layouts.split(",")
    layouts = {}
    for i in range(args.n):
        kind = kinds[i % len(kinds)]  # balanced across layout types
        spec = sample_spec(rng, kind)
        res = runner.render(spec, views=["front", "three_quarter"], resolution=args.resolution)
        tid = f"t{i:03d}"
        for view, path in res.renders.items():
            shutil.copy(path, out / f"{tid}_{view}.png")
        (out / f"{tid}_spec.json").write_text(spec.model_dump_json(indent=2))
        layouts[tid] = kind
        print(f"{tid}: {kind:<13} " + ", ".join(f"{m.name} {m.num_floors}fl {m.roof.type.value}" for m in spec.masses))
    (out / "layouts.json").write_text(json.dumps(layouts, indent=2))


if __name__ == "__main__":
    main()
