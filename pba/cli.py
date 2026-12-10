"""Command-line entry point.

Examples
--------
Text prompt:
    python -m pba.cli --prompt "a three-storey brick townhouse with an L-shaped plan and dormers"

Match a target image (front view, optionally a three-quarter view too):
    python -m pba.cli --target-front eval/targets/t004_front.png --target-three-quarter eval/targets/t004_three_quarter.png
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path

from .agent.graph import build_graph, run_session
from .agent.llm import OpenAIStructuredLLM
from .agent.nodes import AgentSettings
from .agent.tools import McpTools


def load_dotenv(path: Path = Path(".env")) -> None:
    import os

    if path.is_file():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def ask_in_terminal(payload: dict) -> bool:
    print("\n=== Human approval required ===")
    print(payload["question"])
    if payload.get("score") is not None:
        print(f"Best score: {payload['score']:.3f}")
    for view, path in payload["renders"].items():
        print(f"  {view}: {path}")
    return input("Export? [y/N] ").strip().lower() in ("y", "yes")


async def main_async(args: argparse.Namespace) -> None:
    targets = {}
    if args.target_front:
        targets["front"] = str(Path(args.target_front).resolve())
    if args.target_three_quarter:
        targets["three_quarter"] = str(Path(args.target_three_quarter).resolve())
    if not args.prompt and not targets:
        raise SystemExit("Give --prompt and/or at least one target image.")

    workspace = Path(args.workspace)
    settings = AgentSettings(max_massing_iterations=args.massing_iterations,
                             max_detail_iterations=args.detail_iterations, score_threshold=args.threshold,
                             roof_search=not args.no_search, feature_search=not args.no_search,
                             fallback_to_last_valid=not args.no_fallback)
    llm = OpenAIStructuredLLM()
    session = uuid.uuid4().hex[:8]
    read_roots = sorted({str(Path(p).parent) for p in targets.values()})

    async with McpTools.stdio(workspace, read_roots=[Path(p) for p in read_roots]) as tools:
        print(f"MCP tools: {', '.join(await tools.list())}")
        graph = build_graph(llm, tools, settings, require_approval=not args.no_export)
        inputs = {"target_images": targets, "export_name": args.export_name or f"building_{session}"}
        if args.prompt:
            inputs["prompt"] = args.prompt
        t0 = time.time()
        result = await run_session(graph, inputs, session, ask_in_terminal)
        elapsed = time.time() - t0

    print("\n=== Iterations ===")
    for h in result["history"]:
        metric = "IoU  " if h["stage"] == "massing" else "score"
        if h.get("source"):
            print(f"{'search':>8} -> IoU {h['score']:.3f}  changed: {h['changed']}")
            continue
        score = "  n/a" if h["score"] is None else f"{h['score']:.3f}"
        print(f"{h['stage']:>8} [{h['iteration']}] {metric} {score}  changed: {h['changed'] or 'initial'}")
    print(f"\nMassing stage stopped: {result.get('massing_stop_reason')}")
    print(f"Detail stage stopped:  {result.get('stop_reason')}")
    for n in result.get("notes", []):
        if n.startswith(("roof search", "window search", "feature search")):
            print(n)
    print(f"Self-repairs: {result.get('repairs', 0)}   fallbacks to last valid spec: {result.get('fallbacks', 0)}   "
          f"critic overrules: {result.get('overrules', 0)}   "
          f"search: {result.get('search_changes', 0)} changes from {result.get('search_renders', 0)} renders   "
          f"time: {elapsed:.0f}s")
    print(f"Best renders: {result['best']['renders']}")
    if result.get("export_result"):
        print(f"Export: {result['export_result']}")

    log = workspace / "sessions" / f"{session}.json"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps({**{k: v for k, v in result.items() if not k.startswith("__")},
                               "elapsed_s": elapsed, "model": llm.model_name}, indent=2, default=str))
    print(f"Session log: {log}")


def main() -> None:
    p = argparse.ArgumentParser(description="Procedural building agent")
    p.add_argument("--prompt")
    p.add_argument("--target-front")
    p.add_argument("--target-three-quarter")
    p.add_argument("--massing-iterations", type=int, default=4)
    p.add_argument("--detail-iterations", type=int, default=2)
    p.add_argument("--no-search", action="store_true", help="skip the render-and-test roof and feature search")
    p.add_argument("--no-fallback", action="store_true",
                   help="fail the run instead of keeping the last valid spec when the LLM gives no valid spec")
    p.add_argument("--threshold", type=float, default=0.92)
    p.add_argument("--workspace", default="workspace")
    p.add_argument("--export-name")
    p.add_argument("--no-export", action="store_true", help="skip the approval step and never export")
    load_dotenv()
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
