"""Window-detector check for the building types (python -m eval.check_type_windows 12).

Does the window detector still count storeys and windows on the building types? Each sampled building is
rendered front-on (numpy stand-in for Blender) with its type details, and again with porches, steps, bays,
garage doors, canopies, sign bands and glazed fronts switched off."""
import random
import sys
import tempfile

import numpy as np
from PIL import Image
from tests.mesh_runner import render_payload
from pba.typologies import TYPOLOGIES, sample_typology
from pba.spec import BuildingSpec
from pba.measure import window_layout

def plain(spec):
    d = spec.model_dump(mode="json")
    for det in d["details"]:
        det.update(porch=None, front_steps=0, bay_windows=0, bay_full_height=False, garage_door=False)
        det["facade"].update(canopy=False, sign_band=False, curtain_wall=False)
    return BuildingSpec.model_validate(d)

def rows(spec, tmp):
    im = render_payload(spec.build_payload(), "front", 512).astype(np.uint8)
    p = f"{tmp}/f.png"; Image.fromarray(im).save(p)
    lay = window_layout(p)
    reg = [r for r in lay["rows"] if not r["small_windows"]]
    return len(reg), [r["count"] for r in reg]

def main() -> None:
    tmp = tempfile.mkdtemp()
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    for k in TYPOLOGIES:
        same_rows = same_all = storeys_ok = plain_ok = 0
        for seed in range(N):
            s = sample_typology(random.Random(seed), k)
            a, b = rows(s, tmp), rows(plain(s), tmp)
            same_rows += a[0] == b[0]; same_all += a == b
            tallest = max(s.total_floors(i) for i in range(len(s.masses)))
            storeys_ok += a[0] == tallest; plain_ok += b[0] == tallest
        print(f"{k:14s} rows equal to plain: {same_rows}/{N}  rows+counts equal: {same_all}/{N}  rows == tallest storeys: {storeys_ok}/{N} (plain {plain_ok}/{N})")


if __name__ == "__main__":
    main()
