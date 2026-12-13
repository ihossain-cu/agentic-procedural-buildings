"""Offline benchmark of the search on shaped buildings (version 12): outlines, domes, spires, hips.

    python -m eval.shaped --scenario planner --out eval/results_shaped
    python -m eval.shaped --scenario planner --off shape_search      # without the outline search
    python -m eval.shaped --scenario swapped --on shape_kind_search  # the outline search may change the kind

No LLM and no Blender, as eval/wing_roofs.py: the targets are buildings of each kind in
pba.shaped.SHAPED_LAYOUTS (--per-kind of each, seed --seed), rendered front and three-quarter with the
numpy stand-in of tests/mesh_runner.py. The real roof_search node (which now starts with the outline
search) runs through the real MCP server. Each run starts from the true massing with every roof flat,
changed as follows:

  true      the true massing
  planner   what a planner can be expected to give: the right footprint kind but default proportions
            (corner 0.2 on all corners, 8 sides, court 0.5), widths and depths +-8%, colours +-25 levels
  swapped   as planner, and the kind confused with its neighbour: chamfered <-> rounded, a polygon
            drawn as a circle and a circle as an octagon
  rect      as planner, but every shaped mass drawn as a plain rectangle in its box, as the LLM planner
            did with half the kinds in the version 12 run (version 13: the wall-direction measurement
            decides which rectangles the outline search may give a shape)

Scored per building: the footprint kinds (each mass paired with the true mass nearest its centre),
their proportions (corner and court within 0.06 of the truth, sides exact, the same corners), and the
roof types (the sorted list, as eval.run_eval) and roof shapes (type and ridge direction per mass)."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path

from PIL import Image

from pba.agent.nodes import AgentSettings, layout_of, make_nodes, with_blank_details
from pba.agent.search import roof_key
from pba.agent.tools import McpTools
from pba.mcp_server import create_server
from pba.shaped import SHAPED_LAYOUTS, sample_shaped
from pba.spec import BuildingSpec, validate_spec

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests.mesh_runner import MeshRunner, render_payload  # noqa: E402

FLAT = {"type": "flat", "height": 0.0, "ridge_axis": "x", "parapet_height": 0.6, "profile": None}
SCENARIOS = ("true", "planner", "swapped", "rect")
DEFAULTS = {"corner": 0.2, "corners": "all", "sides": 8, "court": 0.5}
SWAP = {"chamfered": "rounded", "rounded": "chamfered", "polygon": "circle", "circle": "polygon"}


def make_targets(out: Path, seed: int, per_kind: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    layouts = {}
    for j in range(per_kind):
        for kind in SHAPED_LAYOUTS:
            spec = sample_shaped(rng, kind)
            tid = f"{kind}_{j}"
            payload = spec.build_payload()
            for v in ("front", "three_quarter"):
                Image.fromarray(render_payload(payload, v, 512)).save(out / f"{tid}_{v}.png")
            (out / f"{tid}_spec.json").write_text(spec.model_dump_json(indent=2))
            layouts[tid] = kind
    (out / "layouts.json").write_text(json.dumps(layouts, indent=2))
    return layouts


def start_massing(truth: BuildingSpec, scenario: str, rng: random.Random) -> dict | None:
    s = with_blank_details(layout_of(truth.model_dump(mode="json")))
    for m in s["masses"]:
        m["roof"] = dict(FLAT)
        if scenario == "true":
            continue
        shape = m.get("shape")
        if shape and shape["kind"] != "rect":
            kind = SWAP.get(shape["kind"], shape["kind"]) if scenario == "swapped" else shape["kind"]
            m["shape"] = None if scenario == "rect" else {"kind": kind, **DEFAULTS}
        for k in ("width", "depth"):
            m[k] = round(m[k] * (1 + rng.uniform(-0.08, 0.08)), 2)
    if scenario != "true":
        for k in ("wall", "roof", "trim"):
            h = s["palette"][k].lstrip("#")
            c = [int(h[j:j + 2], 16) for j in (0, 2, 4)]
            s["palette"][k] = "#" + "".join(f"{max(0, min(255, v + rng.randint(-25, 25))):02x}" for v in c)
    for _ in range(20):            # noise can leave a stacked or touching mass invalid: shrink the noise
        spec, _errs = validate_spec(s)
        if spec is not None:
            return spec.model_dump(mode="json")
        for m, t in zip(s["masses"], truth.masses):
            m["width"], m["depth"] = round((m["width"] + t.width) / 2, 2), round((m["depth"] + t.depth) / 2, 2)
    return None


def _shape_ok(p: dict | None, t: dict | None) -> tuple[bool, bool]:
    """(kind right, kind and proportions right)."""
    pk, tk = (p or {}).get("kind", "rect"), (t or {}).get("kind", "rect")
    if pk != tk:
        return False, False
    if tk in ("chamfered", "rounded"):
        return True, abs(p["corner"] - t["corner"]) <= 0.06 and p["corners"] == t["corners"]
    if tk == "polygon":
        return True, p["sides"] == t["sides"]
    if tk == "courtyard":
        return True, abs(p["court"] - t["court"]) <= 0.06
    return True, True


def score(pred: dict, truth: dict) -> dict:
    pairs = []
    for t in truth["masses"]:
        p = min(pred["masses"], key=lambda m: (m["x"] - t["x"]) ** 2 + (m["y"] - t["y"]) ** 2)
        kind_ok, prop_ok = _shape_ok(p.get("shape"), t.get("shape"))
        pairs.append({"mass": t["name"], "true_shape": (t.get("shape") or {}).get("kind", "rect"),
                      "found_shape": (p.get("shape") or {}).get("kind", "rect"), "kind_ok": kind_ok, "prop_ok": prop_ok,
                      "true_roof": roof_key(t["roof"]), "found_roof": roof_key(p["roof"])})
    return {"kinds_ok": all(p["kind_ok"] for p in pairs), "props_ok": all(p["prop_ok"] for p in pairs),
            "types_ok": sorted(m["roof"]["type"] for m in pred["masses"]) == sorted(m["roof"]["type"] for m in truth["masses"]),
            "roofs_ok": all(p["true_roof"] == p["found_roof"] for p in pairs), "pairs": pairs}


async def run(args) -> None:
    tdir = Path(args.targets).resolve()
    layouts = (json.loads((tdir / "layouts.json").read_text()) if (tdir / "layouts.json").exists()
               else make_targets(tdir, args.seed, args.per_kind))
    off = {k: False for k in args.off.split(",") if k} | {k: True for k in args.on.split(",") if k}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    async with McpTools.in_process(create_server(MeshRunner(out / "workspace"), extra_read_roots=[tdir])) as tools:
        node = make_nodes(None, tools, AgentSettings(**off), None)["roof_search"]
        for tid, kind in sorted(layouts.items())[: args.limit]:
            truth = BuildingSpec.model_validate_json((tdir / f"{tid}_spec.json").read_text())
            s = start_massing(truth, args.scenario, random.Random(args.scenario + tid))
            if s is None:
                print(f"{tid}: start massing invalid, skipped")
                continue
            targets = {v: str(tdir / f"{tid}_{v}.png") for v in ("front", "three_quarter")}
            t0 = time.time()
            r = (await tools.call("score_variants", {"specs": [s], "target_images": targets, "massing_only": True}))["results"][0]
            up = await node({"target_images": targets,
                             "best_massing": {"spec": s, "score": r["iou"], "renders": r["renders"], "iteration": 0}})
            row = {"id": tid, "layout": kind, **score(up.get("spec", s), truth.model_dump(mode="json")),
                   "renders": up["search_renders"], "seconds": round(time.time() - t0, 1), "notes": up["notes"]}
            rows.append(row)
            print(f"{tid:18s} kinds {'ok ' if row['kinds_ok'] else 'BAD'} props {'ok ' if row['props_ok'] else 'BAD'} "
                  f"roofs {'ok ' if row['roofs_ok'] else 'BAD'} "
                  + ", ".join(f"{p['mass']}: {p['true_shape']}->{p['found_shape']} {p['true_roof']}->{p['found_roof']}"
                              for p in row["pairs"]), flush=True)
    title = (f"# Shaped buildings, scenario {args.scenario}" + (f", off: {args.off}" if args.off else "")
             + (f", on: {args.on}" if args.on else ""))
    lines = [title, "", "| Kind | n | Footprint kinds | Kinds and proportions | Roof types | Roof shapes | Renders | Seconds |",
             "|---|---|---|---|---|---|---|---|"]
    for k in (*SHAPED_LAYOUTS, "all"):
        rs = [r for r in rows if k == "all" or r["layout"] == k]
        if rs:
            lines.append(f"| {k} | {len(rs)} | {sum(r['kinds_ok'] for r in rs)} | {sum(r['props_ok'] for r in rs)} | "
                         f"{sum(r['types_ok'] for r in rs)} | {sum(r['roofs_ok'] for r in rs)} | "
                         f"{sum(r['renders'] for r in rs) / len(rs):.0f} | {sum(r['seconds'] for r in rs) / len(rs):.0f} |")
    tag = (args.scenario + (f"_off_{args.off.replace(',', '_')}" if args.off else "")
           + (f"_on_{args.on.replace(',', '_')}" if args.on else ""))
    (out / f"{tag}.md").write_text("\n".join(lines) + "\n")
    (out / f"{tag}.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", choices=SCENARIOS, default="planner")
    p.add_argument("--targets", default="eval/targets_shaped", help="made here on first use (numpy renders)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--per-kind", type=int, default=3)
    p.add_argument("--out", default="eval/results_shaped")
    p.add_argument("--off", default="", help="comma-separated AgentSettings flags to switch off")
    p.add_argument("--on", default="", help="comma-separated AgentSettings flags to switch on (e.g. shape_kind_search)")
    p.add_argument("--limit", type=int, default=None)
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
