"""Run the agent on every benchmark target and report how well it recovers the building.

    python -m eval.run_eval --targets eval/targets

Outputs eval/results/results.csv, eval/results/summary.md and one full session
log per target in eval/results/sessions/ (every iteration's spec, renders,
overlays, measurements and critic notes). Use --out to keep runs apart, e.g.
--out eval/results_baseline. Report these numbers (not estimates) when you
describe the project.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import statistics
import time
from pathlib import Path

from pba.agent.graph import build_graph, run_session
from pba.agent.llm import OpenAIStructuredLLM
from pba.agent.nodes import AgentSettings
from pba.agent.tools import McpTools
from pba.cli import load_dotenv
from pba.spec import BuildingSpec, param_report


async def run(args) -> None:
    targets_dir = Path(args.targets).resolve()
    ids = sorted(p.name.removesuffix("_spec.json") for p in targets_dir.glob("*_spec.json"))[: args.limit]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    llm = OpenAIStructuredLLM()
    settings = AgentSettings(max_massing_iterations=args.massing_iterations,
                             max_detail_iterations=args.detail_iterations, score_threshold=args.threshold,
                             roof_search=not args.no_search, feature_search=not args.no_search,
                             fallback_to_last_valid=not args.no_fallback, roof_score=args.roof_score,
                             footprint_search=args.footprint_search)
    rows = []
    tid_layout = {}
    layouts_file = targets_dir / "layouts.json"
    if layouts_file.exists():
        tid_layout = json.loads(layouts_file.read_text())
    async with McpTools.stdio(Path(args.workspace), read_roots=[targets_dir]) as tools:
        graph = build_graph(llm, tools, settings, require_approval=False)
        for tid in ids:
            truth = BuildingSpec.model_validate_json((targets_dir / f"{tid}_spec.json").read_text())
            targets = {v: str(targets_dir / f"{tid}_{v}.png") for v in args.views.split(",")}
            t0 = time.time()
            try:
                result = await run_session(graph, {"target_images": targets, "export_name": tid}, tid, lambda _: False)
            except Exception as exc:  # keep going; failures are part of the result
                rows.append({"id": tid, "error": str(exc)[:200]})
                print(f"{tid}: ERROR {exc}")
                continue
            sessions = out_dir / "sessions"
            sessions.mkdir(exist_ok=True)
            (sessions / f"{tid}.json").write_text(json.dumps(
                {k: v for k, v in result.items() if not k.startswith("__")}, indent=2, default=str))
            best = BuildingSpec.model_validate(result["best"]["spec"])
            rep = param_report(best, truth)
            massing = [h for h in result["history"] if h["stage"] == "massing" and not h.get("source")]
            detail = [h for h in result["history"] if h["stage"] == "details"]
            row = {
                "id": tid,
                "layout": tid_layout.get(tid, ""),
                "initial_massing_iou": massing[0]["score"],
                "final_massing_iou": result["best_massing"]["score"],
                "initial_score": detail[0]["score"],
                "final_score": result["best"]["score"],
                "massing_iterations": len(massing),
                "detail_iterations": len(detail),
                "self_repairs": result.get("repairs", 0),
                "spec_fallbacks": result.get("fallbacks", 0),
                "critic_overrules": result.get("overrules", 0),
                "search_changes": result.get("search_changes", 0),
                "search_renders": result.get("search_renders", 0),
                "seconds": round(time.time() - t0, 1),
                **rep,
            }
            rows.append(row)
            print(f"{tid}: IoU {row['initial_massing_iou']:.3f} -> {row['final_massing_iou']:.3f}, "
                  f"score {row['initial_score']:.3f} -> {row['final_score']:.3f}")

    ok = [r for r in rows if "error" not in r]
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k != "id", k))
    with open(out_dir / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    def pct(key):
        return f"{100 * sum(bool(r[key]) for r in ok) / len(ok):.0f}%" if ok else "n/a"

    def mean(key):
        return f"{statistics.mean(r[key] for r in ok):.3f}" if ok else "n/a"

    summary = f"""# Evaluation summary

Targets: {len(rows)} ({len(ok)} completed, {len(rows) - len(ok)} errors)
Model: {llm.model_name}; iterations {args.massing_iterations} massing + {args.detail_iterations} detail; search {'off' if args.no_search else 'on'}; fallback {'off' if args.no_fallback else 'on'}; roof score {args.roof_score}; footprint search {'on' if args.footprint_search else 'off'}; threshold {args.threshold}; views {args.views}

| Metric | Value |
|---|---|
| **Stage 1: massing** | |
| Mean silhouette IoU, massing planner only | {mean('initial_massing_iou')} |
| Mean silhouette IoU, after massing critic | {mean('final_massing_iou')} |
| Mass count correct | {pct('mass_count_correct')} |
| Stacking (tower/setback) correct | {pct('stacked_correct')} |
| Tallest storey count exact | {pct('tallest_floors_correct')} |
| Roof types correct (all masses) | {pct('roof_types_correct')} |
| Mean aspect-ratio relative error | {mean('aspect_ratio_rel_error')} |
| **Stage 2: details** | |
| Mean image score, detail planner only | {mean('initial_score')} |
| Mean image score, after detail critic | {mean('final_score')} |
| Main-mass windows per floor exact | {pct('main_windows_correct')} |
| Mean feature accuracy (8 detail features) | {mean('feature_accuracy')} |
| Building type correct (house / townhouse / mall / generic) | {pct('building_type_correct')} |
| Mean building-type feature accuracy (10 features) | {mean('type_feature_accuracy')} |
| Footprint kinds correct (rect / chamfered / rounded / polygon / circle / courtyard) | {pct('shape_kinds_correct')} |
| Mean shape feature accuracy (7 features: shaped footprint, dome, spire, portico, colonnade, bay shapes, oriels) | {mean('shape_feature_accuracy')} |
| **Cost** | |
| Mean massing / detail iterations | {mean('massing_iterations')} / {mean('detail_iterations')} |
| Mean self-repairs per run | {mean('self_repairs')} |
| Runs that kept the last valid spec (no valid LLM answer after repairs) | {pct('spec_fallbacks')} |
| Mean critic overrules per run (stopped too early, sent back) | {mean('critic_overrules')} |
| Mean changes made by render-and-test search | {mean('search_changes')} |
| Mean candidate renders for search | {mean('search_renders')} |
| Mean seconds per target | {mean('seconds')} |
"""
    kinds = sorted({r.get("layout", "") for r in ok if r.get("layout")})
    if kinds:
        summary += "\n## By layout\n\n| Layout | n | Massing IoU | Final score | Masses correct | Feature accuracy |\n|---|---|---|---|---|---|\n"
        for k in kinds:
            rs = [r for r in ok if r.get("layout") == k]
            summary += (f"| {k} | {len(rs)} | {statistics.mean(r['final_massing_iou'] for r in rs):.3f} | "
                        f"{statistics.mean(r['final_score'] for r in rs):.3f} | "
                        f"{100 * sum(r['mass_count_correct'] for r in rs) / len(rs):.0f}% | "
                        f"{statistics.mean(r['feature_accuracy'] for r in rs):.2f} |\n")
    (out_dir / "summary.md").write_text(summary)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    print("\n" + summary)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--targets", default="eval/targets")
    p.add_argument("--out", default="eval/results")
    p.add_argument("--workspace", default="workspace")
    p.add_argument("--views", default="front,three_quarter")
    p.add_argument("--massing-iterations", type=int, default=4)
    p.add_argument("--detail-iterations", type=int, default=2)
    p.add_argument("--no-search", action="store_true", help="skip the render-and-test roof and feature search")
    p.add_argument("--no-fallback", action="store_true",
                   help="fail the run instead of keeping the last valid spec when the LLM gives no valid spec")
    p.add_argument("--roof-score", choices=["region", "whole"], default="region",
                   help="roof search scores each roof where it can appear (region) or on the whole image")
    p.add_argument("--footprint-search", action="store_true",
                   help="refine footprints and storey heights before the roof search (off by default)")
    p.add_argument("--threshold", type=float, default=0.95)
    p.add_argument("--limit", type=int, default=None)
    load_dotenv()
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
