"""Offline benchmark of the roof search on L, T and U plans, from massings with planner-style errors.

    python -m eval.wing_roofs --scenario visible --out eval/results_wings
    python -m eval.wing_roofs --scenario noise --off palette_fit,wing_pairs   # the search before version 11

No LLM and no Blender: the targets are the L, T and U buildings of `eval.make_targets` (--seeds, 24
buildings each, so seed 0 gives t001, t002, t003, ...), rendered with the numpy stand-in of
tests/mesh_runner.py (silhouette IoU >= 0.999 against Blender). The real roof_search node runs through
the real MCP server. Each run starts from the true massing, every roof flat, changed as the planner
changes it in the quick benchmark runs:

  true     the true massing
  noise    every width and depth +-8%, wall/roof/trim colours +-25 levels per channel
  visible  as noise, and each wing drawn only where it stands in front of the main body (t001: 7 m
           instead of 14 m; the README's "too shallow" wings)
  one_u    U plans only: the main body 2.5 m off-centre, one wing as in visible, the other one missing

Scored: number of masses, roof types (the sorted list, as eval.run_eval), and every mass's roof shape
(type and ridge direction) after pairing masses by nearest centre."""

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
from pba.spec import LAYOUTS, BuildingSpec, sample_spec, validate_spec

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests.mesh_runner import MeshRunner, render_payload  # noqa: E402

FLAT = {"type": "flat", "height": 0.0, "ridge_axis": "x", "parapet_height": 0.6}
SCENARIOS = ("true", "noise", "visible", "one_u")


def make_targets(out: Path, seeds: list[int]) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    layouts = {}
    for seed in seeds:
        rng = random.Random(seed)
        for i in range(24):
            kind = LAYOUTS[i % len(LAYOUTS)]
            spec = sample_spec(rng, kind)       # same draws as eval.make_targets --seed <seed>
            if kind not in ("L", "T", "U"):
                continue
            tid = f"s{seed}t{i:03d}"
            payload = spec.build_payload()
            for v in ("front", "three_quarter"):
                Image.fromarray(render_payload(payload, v, 512)).save(out / f"{tid}_{v}.png")
            (out / f"{tid}_spec.json").write_text(spec.model_dump_json(indent=2))
            layouts[tid] = kind
    (out / "layouts.json").write_text(json.dumps(layouts, indent=2))
    return layouts


def start_massing(truth: BuildingSpec, scenario: str, rng: random.Random) -> dict | None:
    s = with_blank_details(layout_of(truth.model_dump(mode="json")))
    ms = s["masses"]
    main = ms[0]
    if scenario != "true":
        mfront = main["y"] - main["depth"] / 2
        if scenario in ("visible", "one_u"):
            for m in ms[1:]:
                front = m["y"] - m["depth"] / 2
                m["depth"], m["y"] = round(mfront - front, 2), round(front + (mfront - front) / 2, 2)
        for m in ms:
            for k in ("width", "depth"):
                m[k] = round(m[k] * (1 + rng.uniform(-0.08, 0.08)), 2)
        for k in ("wall", "roof", "trim"):
            h = s["palette"][k].lstrip("#")
            c = [int(h[j:j + 2], 16) for j in (0, 2, 4)]
            s["palette"][k] = "#" + "".join(f"{max(0, min(255, v + rng.randint(-25, 25))):02x}" for v in c)
        if scenario == "one_u":
            main["x"] = round(main["x"] + 2.5, 2)
            s["masses"], s["details"] = ms[:2], s["details"][:2]
        mfront = main["y"] - main["depth"] / 2
        for m in s["masses"][1:] if scenario in ("visible", "one_u") else []:
            front = m["y"] - m["depth"] / 2           # keep the wing touching the main body after the noise
            m["depth"] = round(mfront - front + 0.05, 2)
            m["y"] = round(front + m["depth"] / 2, 2)
            lim = (main["width"] - m["width"]) / 2
            m["x"] = round(min(max(m["x"], main["x"] - lim), main["x"] + lim), 2)
    for m in s["masses"]:
        m["roof"] = dict(FLAT)
    spec, _ = validate_spec(s)
    return spec.model_dump(mode="json") if spec is not None else None


def score(pred: dict, truth: dict) -> dict:
    pairs = []
    for t in truth["masses"]:
        p = min(pred["masses"], key=lambda m: (m["x"] - t["x"]) ** 2 + (m["y"] - t["y"]) ** 2)
        pairs.append({"mass": t["name"], "true": roof_key(t["roof"]), "found": roof_key(p["roof"]),
                      "true_depth": t["depth"], "found_depth": p["depth"]})
    return {"masses_ok": len(pred["masses"]) == len(truth["masses"]),
            "types_ok": sorted(m["roof"]["type"] for m in pred["masses"]) == sorted(m["roof"]["type"] for m in truth["masses"]),
            "shapes_ok": all(p["true"] == p["found"] for p in pairs), "pairs": pairs}


async def run(args) -> None:
    tdir = Path(args.targets).resolve()
    layouts = (json.loads((tdir / "layouts.json").read_text()) if (tdir / "layouts.json").exists()
               else make_targets(tdir, [int(x) for x in args.seeds.split(",")]))
    off = {k: False for k in args.off.split(",") if k}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    async with McpTools.in_process(create_server(MeshRunner(out / "workspace"), extra_read_roots=[tdir])) as tools:
        node = make_nodes(None, tools, AgentSettings(**off), None)["roof_search"]
        for tid, kind in sorted(layouts.items())[: args.limit]:
            if args.scenario == "one_u" and kind != "U":
                continue
            truth = BuildingSpec.model_validate_json((tdir / f"{tid}_spec.json").read_text())
            rng = random.Random(("oneU" if args.scenario == "one_u" else "visible") + tid)
            s = start_massing(truth, args.scenario, rng)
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
            print(f"{tid} {kind} roofs {'ok ' if row['types_ok'] else 'BAD'} "
                  + ", ".join(f"{p['mass']} {p['true']}->{p['found']}" for p in row["pairs"]), flush=True)
    lines = [f"# Wing roofs, scenario {args.scenario}" + (f", off: {args.off}" if args.off else ""), "",
             "| Layout | n | Masses correct | Roof types correct | Roof shapes correct | Renders | Seconds |",
             "|---|---|---|---|---|---|---|"]
    for k in ("L", "T", "U", "all"):
        rs = [r for r in rows if k == "all" or r["layout"] == k]
        if rs:
            lines.append(f"| {k} | {len(rs)} | {sum(r['masses_ok'] for r in rs)} | {sum(r['types_ok'] for r in rs)} | "
                         f"{sum(r['shapes_ok'] for r in rs)} | {sum(r['renders'] for r in rs) / len(rs):.0f} | "
                         f"{sum(r['seconds'] for r in rs) / len(rs):.0f} |")
    (out / f"{args.scenario}.md").write_text("\n".join(lines) + "\n")
    (out / f"{args.scenario}.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", choices=SCENARIOS, default="visible")
    p.add_argument("--targets", default="eval/targets_wings", help="made here on first use (numpy renders)")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--out", default="eval/results_wings")
    p.add_argument("--off", default="", help="comma-separated AgentSettings flags to switch off")
    p.add_argument("--limit", type=int, default=None)
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
