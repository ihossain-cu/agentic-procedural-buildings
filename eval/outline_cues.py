"""How well the wall-direction measurement (pba.measure.wall_directions) tells shaped footprints from
rectangular ones, with no LLM (version 13).

    python -m eval.outline_cues                                   # numpy stand-in renders
    python -m eval.outline_cues --targets eval/targets_shaped_blender --targets eval/targets   # Blender
    python -m eval.outline_cues --figure docs/wall_directions.png      # the README figure

With no --targets, buildings are sampled (seed --seed, --per-kind of each kind) from the shaped kinds
(pba.shaped), the rectangular layouts (spec.LAYOUTS) and the building types (pba.typologies), and
rendered in the three-quarter view with the numpy stand-in of tests/mesh_runner.py. With --targets, the
three-quarter renders and specs of benchmark target folders (eval.make_targets) are read instead.

A building counts as flagged when the measurement finds at least one stretch of wall that is not
square to the front. Shaped kinds should be flagged; rectangular ones should not. Courtyards are
listed apart: their outline is a rectangle, so this measurement cannot see them. The reading
(cut, facets, curve) is checked against the kinds of the building's ground masses."""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from pba.measure import wall_directions
from pba.shaped import SHAPED_LAYOUTS, sample_shaped
from pba.spec import LAYOUTS, BuildingSpec, sample_spec
from pba.typologies import TYPOLOGIES, sample_typology

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# what each footprint kind should read as
READINGS = {"chamfered": {"cut"}, "rounded": {"curve"}, "circle": {"curve"}, "polygon": {"cut", "facets"}}


def visible_kinds(spec: BuildingSpec) -> set[str]:
    """Kinds of the ground masses (the measurement reads the base only)."""
    return {(m.shape.kind if m.shape else "rect") for m in spec.masses if m.on_top_of is None}


def sampled(seed: int, per_kind: int, out: Path) -> list[tuple[str, str, Path, BuildingSpec]]:
    from tests.mesh_runner import render_payload
    rng = random.Random(seed)
    items = []
    for j in range(per_kind):
        for kind in (*SHAPED_LAYOUTS, *LAYOUTS, *TYPOLOGIES):
            if kind in SHAPED_LAYOUTS:
                spec = sample_shaped(rng, kind)
            elif kind in TYPOLOGIES:
                spec = sample_typology(rng, kind)
            else:
                spec = sample_spec(rng, kind)
            path = out / f"{kind}_{j}_three_quarter.png"
            Image.fromarray(render_payload(spec.build_payload(), "three_quarter", 512)).save(path)
            items.append((f"{kind}_{j}", kind, path, spec))
    return items


def from_targets(folders: list[str]) -> list[tuple[str, str, Path, BuildingSpec]]:
    items = []
    for folder in folders:
        d = Path(folder)
        layouts = json.loads((d / "layouts.json").read_text())
        for tid, kind in layouts.items():
            spec = BuildingSpec.model_validate_json((d / f"{tid}_spec.json").read_text())
            items.append((f"{d.name}/{tid}", kind, d / f"{tid}_three_quarter.png", spec))
    return items


def figure(path: Path, seed: int = 0) -> None:
    """Three-quarter stand-in renders with the base coloured by measured direction: grey = square to the
    front, orange = a straight angled wall, blue = a curve."""
    from PIL import ImageDraw
    from pba.measure import _column_directions, _square
    from tests.mesh_runner import render_payload
    kinds = ("chamfered_block", "chapel", "pavilion", "rotunda", "corner_tower", "L")
    tiles = []
    for kind in kinds:
        rng = random.Random(seed + (2 if kind == "chamfered_block" else 0))
        spec = sample_spec(rng, kind) if kind in LAYOUTS else sample_shaped(rng, kind)
        rgba = render_payload(spec.build_payload(), "three_quarter", 512)
        img = Image.new("RGB", (512, 512), "white")
        img.paste(Image.fromarray(rgba), mask=Image.fromarray(rgba[..., 3]))
        tmp = path.parent / f"_{kind}.png"
        Image.fromarray(rgba).save(tmp)
        cues = wall_directions(tmp)
        mask = rgba[..., 3] > 127
        cols, ang = _column_directions(mask, "three_quarter")
        draw = ImageDraw.Draw(img)
        bottom = mask.shape[0] - np.argmax(mask[::-1, cols], axis=0)
        x0, span = cols[0], cols[-1] + 1 - cols[0]
        for c, b, a in zip(cols, bottom, ang):
            colour = (160, 160, 160)
            for st in cues["stretches"]:
                if st["x"][0] <= (c - x0) / span <= st["x"][1]:
                    colour = (60, 110, 220) if st["reading"] == "curve" else (235, 120, 20)
            if np.isnan(a) or _square(a):
                pass
            draw.line([(c, b + 2), (c, b + 9)], fill=colour)
        label = kind.replace("_", " ") + ": " + (", ".join(
            f"{st['reading']} {'/'.join(str(w['angle']) for w in st['walls'])}"
            + (f" (sides {'/'.join(map(str, st['sides']))})" if st["sides"] else "") for st in cues["stretches"]) or "all square")
        draw.text((12, 480), label, fill=(0, 0, 0))
        tiles.append(img.crop((0, 40, 512, 500)))
        tmp.unlink()
    w, h = tiles[0].size
    sheet = Image.new("RGB", (3 * w, 2 * h), "white")
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % 3) * w, (k // 3) * h))
    sheet.save(path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--per-kind", type=int, default=3)
    p.add_argument("--targets", action="append", default=[])
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--figure", default=None, help="write the README figure here and stop")
    args = p.parse_args()
    if args.figure:
        figure(Path(args.figure), args.seed)
        return

    tmp = Path(tempfile.mkdtemp(prefix="outline_cues_"))
    items = from_targets(args.targets) if args.targets else sampled(args.seed, args.per_kind, tmp)
    rows: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])   # kind -> n, flagged, reading right
    for tid, kind, path, spec in items:
        cues = wall_directions(path)
        kinds = visible_kinds(spec) - {"rect"}
        flagged = bool(cues["stretches"])
        readings = {s["reading"] for s in cues["stretches"]}
        right = flagged and any(readings & READINGS.get(k, set()) for k in kinds)
        r = rows[kind]
        r[0] += 1
        r[1] += flagged
        r[2] += right
        if args.verbose or (flagged != bool(kinds)):
            print(f"{tid:<28} kinds {sorted(visible_kinds(spec))} flagged {flagged} "
                  + "; ".join(f"x {s['x'][0]:.2f}-{s['x'][1]:.2f} {s['reading']} {[w['angle'] for w in s['walls']]}"
                              for s in cues["stretches"]))

    def table(kinds: tuple[str, ...], title: str, shaped: bool) -> None:
        kinds = tuple(k for k in kinds if k in rows)
        if not kinds:
            return
        print(f"\n{title}\n\n| Kind | n | Flagged |" + (" Reading fits |" if shaped else ""))
        print("|---|---|---|" + ("---|" if shaped else ""))
        tot = [0, 0, 0]
        for k in kinds:
            n, f, r = rows[k]
            tot = [a + b for a, b in zip(tot, (n, f, r))]
            print(f"| {k} | {n} | {f} |" + (f" {r} |" if shaped else ""))
        print(f"| all | {tot[0]} | {tot[1]} |" + (f" {tot[2]} |" if shaped else ""))

    table(tuple(k for k in SHAPED_LAYOUTS if k != "courtyard"), "Shaped footprints (should be flagged)", True)
    table(("courtyard",), "Courtyards (a rectangular outline: not visible to this measurement)", False)
    table((*LAYOUTS, *TYPOLOGIES), "Rectangular masses (should not be flagged)", False)


if __name__ == "__main__":
    main()
