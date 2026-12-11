"""MCP server that exposes the procedural building generator as tools.

Any MCP client (the LangGraph agents in this repo, Claude Desktop, an IDE agent)
can discover and call these tools over stdio:

    python -m pba.mcp_server

Tools
-----
get_building_schema   read-only   JSON schema of BuildingSpec
validate_building     read-only   check a spec, return readable errors
render_building       sandboxed   build + render into <workspace>/runs/<id>/ (optionally massing only)
compare_to_target     read-only   IoU / SSIM between a render and a target image
diagnose_difference   sandboxed   scores + overlay image + where the silhouettes differ
count_windows         read-only   detect facade windows in a front view: rows, columns, counts
score_variants        sandboxed   render several candidate specs and score each against the targets
export_blend          writes      save a .blend into <workspace>/exports/ (agent asks a human first)

Expected failures (invalid spec, Blender error, bad path) come back as
{"ok": false, "error": ...} so the calling agent can read and repair them.
All file access is confined to the workspace directory (PBA_WORKSPACE).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from PIL import Image
from mcp.types import ToolAnnotations

from .blender_runner import VIEWS, BlenderError, BlenderRunner, render_many
from .camera import roof_region_mask
from .measure import describe_layout, detail_error, diagnose, layout_distance, region_compare, window_layout
from .metrics import compare_images
from .spec import BuildingSpec, validate_spec

SAFE_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _width(path: str) -> int:
    with Image.open(path) as im:
        return im.size[0]


def create_server(runner: BlenderRunner, extra_read_roots: list[Path] | None = None) -> MCPServer:
    """Build the server around a runner. Tests inject a fake runner."""
    workspace = runner.workspace
    read_roots = [workspace] + [Path(p).resolve() for p in (extra_read_roots or [])]
    server = MCPServer(
        "procedural-buildings",
        instructions=(
            "Procedural building generator backed by Blender. Call get_building_schema first, "
            "then render_building with a spec. Fix any validation errors before rendering."
        ),
    )

    def readable(p: str) -> Path | None:
        path = Path(p)
        if not path.is_absolute():
            path = workspace / path
        return path if any(_inside(path, r) for r in read_roots) and path.is_file() else None

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def get_building_schema() -> dict:
        """Return the JSON schema for a building spec (field ranges, defaults and descriptions)."""
        return BuildingSpec.model_json_schema()

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def validate_building(spec: dict) -> dict:
        """Validate a building spec. Returns the normalised spec or a list of errors to fix."""
        parsed, errors = validate_spec(spec)
        if parsed is None:
            return {"ok": False, "errors": errors}
        return {"ok": True, "spec": parsed.model_dump(mode="json")}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True))
    def render_building(
        spec: dict, views: list[str] | None = None, resolution: int = 512, massing_only: bool = False
    ) -> dict:
        """Build the spec in Blender and render it. views: any of 'front', 'three_quarter'.

        massing_only=true renders plain volumes and roofs with every facade and roof detail off
        (use it while deciding the layout). Returns PNG paths (transparent background) and stats."""
        parsed, errors = validate_spec(spec)
        if parsed is None:
            return {"ok": False, "errors": errors}
        views = views or ["front", "three_quarter"]
        if any(v not in VIEWS for v in views):
            return {"ok": False, "errors": [f"views must be a subset of {list(VIEWS)}"]}
        if not 64 <= resolution <= 2048:
            return {"ok": False, "errors": ["resolution must be between 64 and 2048"]}
        try:
            res = runner.render(parsed, views=views, resolution=resolution, massing_only=massing_only)
        except BlenderError as exc:
            return {"ok": False, "errors": [str(exc)]}
        return {"ok": True, "run_id": res.run_id, "renders": res.renders, "stats": res.stats}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def compare_to_target(render_path: str, target_path: str) -> dict:
        """Score how closely a render matches a target image (silhouette IoU, SSIM, combined score 0-1)."""
        r, t = readable(render_path), readable(target_path)
        if r is None or t is None:
            return {"ok": False, "errors": ["both images must be existing files inside the allowed folders"]}
        return {"ok": True, **compare_images(r, t)}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True))
    def diagnose_difference(render_path: str, target_path: str) -> dict:
        """Compare a render with a target and explain where they differ.

        Writes an overlay PNG (red = only in the target, blue = only in the render, grey = both) and
        returns IoU/SSIM/score plus notes such as 'strip 3/8: outline lower than the target by 12%'."""
        r, t = readable(render_path), readable(target_path)
        if r is None or t is None:
            return {"ok": False, "errors": ["both images must be existing files inside the allowed folders"]}
        out_dir = r.parent if _inside(r, workspace) else workspace / "runs"
        overlay = out_dir / f"overlay_{r.stem}.png"
        return {"ok": True, **diagnose(r, t, overlay)}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def count_windows(image_path: str) -> dict:
        """Detect facade windows in a FRONT view image and group them into rows (storeys) and columns.

        Positions are normalised to the building's outline: x 0 = left edge, 1 = right; z 0 = ground, 1 = top.
        Rows of small windows at the top are flagged as likely dormers; very wide ones as shop windows."""
        p = readable(image_path)
        if p is None:
            return {"ok": False, "errors": ["image must be an existing file inside the allowed folders"]}
        layout = window_layout(p)
        return {"ok": True, "summary": describe_layout(layout), **layout}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True))
    def score_variants(specs: list[dict], target_images: dict[str, str], massing_only: bool = False,
                       resolution: int = 512, count_windows: bool = False,
                       roof_region_mass: int | None = None) -> dict:
        """Render each candidate spec and score it against the target images (keys: 'front', 'three_quarter').

        Per candidate: mean silhouette IoU, mean detail_error (blurred colour difference, lower is better),
        mean combined score and render paths. Used to settle discrete choices (roof type, on/off features)
        by testing them instead of guessing. With count_windows=true, each result also carries the window
        rows detected in its front view and their distance to the target's (0 = same layout; counts
        and window positions both count, so a partly hidden facade still has a measurable distance).
        With roof_region_mass=i, each result also carries roof_iou and roof_detail_error: the same two
        measures inside the region where mass i's roof can appear (used to compare roof types).
        At most 40 candidates per call."""
        if not specs or len(specs) > 40:
            return {"ok": False, "errors": ["give between 1 and 40 specs"]}
        targets = {}
        for view, path in target_images.items():
            t = readable(path)
            if view not in VIEWS or t is None:
                return {"ok": False, "errors": [f"bad target for view {view!r}"]}
            targets[view] = t
        if not targets:
            return {"ok": False, "errors": ["give at least one target image"]}
        target_layout = window_layout(targets["front"]) if count_windows and "front" in targets else None
        parsed_specs, results = [], [None] * len(specs)
        for k, spec in enumerate(specs):
            parsed, errors = validate_spec(spec)
            if parsed is None:
                results[k] = {"ok": False, "errors": errors}
            else:
                parsed_specs.append((k, parsed))
        if parsed_specs:
            many = getattr(runner, "render_many", None)
            try:
                rendered = (many([p for _, p in parsed_specs], views=list(targets), resolution=resolution,
                                 massing_only=massing_only) if many else
                            render_many(runner, [p for _, p in parsed_specs], views=list(targets),
                                        resolution=resolution, massing_only=massing_only))
            except BlenderError as exc:
                rendered = [exc] * len(parsed_specs)
            for (k, parsed), res in zip(parsed_specs, rendered):
                if isinstance(res, Exception):
                    results[k] = {"ok": False, "errors": [str(res)]}
                    continue
                per = {v: {**compare_images(res.renders[v], t), "detail_error": detail_error(res.renders[v], t)}
                       for v, t in targets.items()}
                mean = lambda key: round(sum(p[key] for p in per.values()) / len(per), 5)
                results[k] = {"ok": True, "iou": mean("iou"), "score": mean("score"),
                              "detail_error": mean("detail_error"), "renders": res.renders, "per_view": per}
                if roof_region_mass is not None:
                    shown = parsed.massing_only() if massing_only else parsed
                    if not 0 <= roof_region_mass < len(shown.masses):
                        results[k] = {"ok": False, "errors": [f"roof_region_mass {roof_region_mass} is not a mass index"]}
                        continue
                    reg = [region_compare(res.renders[v], t,
                                          roof_region_mask(shown, roof_region_mass, v, _width(res.renders[v])))
                           for v, t in targets.items()]
                    results[k]["roof_iou"] = round(sum(r["iou"] for r in reg) / len(reg), 5)
                    results[k]["roof_detail_error"] = round(sum(r["detail_error"] for r in reg) / len(reg), 5)
                if count_windows and "front" in targets:
                    lay = window_layout(res.renders["front"])
                    results[k]["window_signature"] = lay["signature"]
                    results[k]["window_distance"] = layout_distance(lay, target_layout)
        return {"ok": True, "results": results}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False))
    def export_blend(spec: dict, name: str) -> dict:
        """Save the building as <workspace>/exports/<name>.blend. Overwrites an existing file of that name.

        Callers should get human approval before using this tool."""
        if not SAFE_NAME.match(name):
            return {"ok": False, "errors": ["name may contain only letters, digits, '_' and '-' (max 64)"]}
        parsed, errors = validate_spec(spec)
        if parsed is None:
            return {"ok": False, "errors": errors}
        target = workspace / "exports" / f"{name}.blend"
        try:
            runner.render(parsed, views=["front"], resolution=256, save_blend=target)
        except BlenderError as exc:
            return {"ok": False, "errors": [str(exc)]}
        return {"ok": True, "path": str(target)}

    return server


def main() -> None:
    workspace = Path(os.environ.get("PBA_WORKSPACE", "workspace"))
    extra = [Path(p) for p in os.environ.get("PBA_READ_ROOTS", "").split(os.pathsep) if p]
    runner = BlenderRunner(workspace, engine=os.environ.get("PBA_ENGINE", "WORKBENCH"))
    create_server(runner, extra_read_roots=extra).run("stdio")


if __name__ == "__main__":
    main()
