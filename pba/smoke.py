"""Check that Blender builds and renders correctly, with no LLM involved.

    python -m pba.smoke                 # full detail
    python -m pba.smoke --massing-only  # what the massing stage sees

Renders four example buildings into workspace/runs/smoke_*/ that between them use
every feature: wings, a podium tower, setback tiers, all four roof types,
storefronts, cornices, floor bands, pilasters, balconies, dormers, chimneys and
rooftop units. Open the PNGs to confirm the geometry looks right.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .blender_runner import BlenderRunner
from .spec import BuildingSpec


def facade(n, w=1.2, h=1.5, **flags):
    return {"windows_per_floor": n, "window_width": w, "window_height": h, "window_sill_height": 0.9, **flags}


EXAMPLES = {
    "L_townhouse": {
        "palette": {"wall": "#e8e0d0", "roof": "#7a3b2e", "trim": "#ffffff"},
        "masses": [
            {"name": "main", "width": 18, "depth": 10, "num_floors": 3,
             "roof": {"type": "gable", "height": 4.0, "ridge_axis": "x"}},
            {"name": "right wing", "x": 6.5, "y": -6.0, "width": 5, "depth": 12, "num_floors": 2,
             "roof": {"type": "gable", "height": 3.0, "ridge_axis": "y"}},
        ],
        "details": [
            {"facade": facade(6, cornice=True), "dormers": 3, "chimneys": 2},
            {"facade": facade(2), "has_door": True},
        ],
    },
    "U_civic": {
        "palette": {"wall": "#c9b79c", "roof": "#3b4a5a", "trim": "#f5f1e8"},
        "masses": [
            {"name": "main", "width": 30, "depth": 12, "num_floors": 3, "roof": {"type": "mansard", "height": 3.5}},
            {"name": "left wing", "x": -11, "y": -8, "width": 8, "depth": 10, "num_floors": 3,
             "roof": {"type": "flat", "parapet_height": 0.8}},
            {"name": "right wing", "x": 11, "y": -8, "width": 8, "depth": 10, "num_floors": 3,
             "roof": {"type": "flat", "parapet_height": 0.8}},
        ],
        "details": [
            {"facade": facade(10, cornice=True, floor_bands=True, pilasters=True), "has_door": True, "dormers": 4},
            {"facade": facade(3, cornice=True, floor_bands=True), "chimneys": 1},
            {"facade": facade(3, cornice=True, floor_bands=True), "chimneys": 1},
        ],
    },
    "podium_tower": {
        "ground_floor_height": 4.5, "floor_height": 3.4,
        "palette": {"wall": "#a9b8c2", "roof": "#34495e", "trim": "#e6e6e6"},
        "masses": [
            {"name": "podium", "width": 34, "depth": 22, "num_floors": 2, "roof": {"type": "flat", "parapet_height": 1.0}},
            {"name": "tower", "x": 3, "width": 16, "depth": 13, "num_floors": 12, "on_top_of": 0,
             "roof": {"type": "flat", "parapet_height": 0.5}},
        ],
        "details": [
            {"facade": facade(8, w=1.8, storefront=True, cornice=True), "has_door": True},
            {"facade": facade(6, w=1.6, h=2.0, floor_bands=True), "rooftop_units": 3},
        ],
    },
    "setback_apartments": {
        "palette": {"wall": "#b5651d", "roof": "#4a3b32", "trim": "#e8dcc8"},
        "masses": [
            {"name": "base", "width": 28, "depth": 18, "num_floors": 4, "roof": {"type": "flat", "parapet_height": 0.6}},
            {"name": "tier 2", "width": 22, "depth": 13, "num_floors": 3, "on_top_of": 0,
             "roof": {"type": "flat", "parapet_height": 0.6}},
            {"name": "top", "width": 15, "depth": 9, "num_floors": 2, "on_top_of": 1,
             "roof": {"type": "hip", "height": 3.0}},
        ],
        "details": [
            {"facade": facade(8, storefront=True, floor_bands=True), "has_door": True, "has_balconies": True},
            {"facade": facade(6), "has_balconies": True},
            {"facade": facade(4), "chimneys": 1},
        ],
    },
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--massing-only", action="store_true")
    args = p.parse_args()
    runner = BlenderRunner(Path("workspace"))
    for name, data in EXAMPLES.items():
        spec = BuildingSpec.model_validate(data)
        suffix = "_massing" if args.massing_only else ""
        res = runner.render(spec, views=["front", "three_quarter"], resolution=512,
                            run_id=f"smoke_{name}{suffix}", massing_only=args.massing_only)
        s = res.stats
        print(f"{name}: {s['masses']} masses, {s['objects']} objects, {s['windows']} windows, "
              f"{s['dormers']} dormers, {s['chimneys']} chimneys, {s['rooftop_units']} rooftop units")
        for view, path in res.renders.items():
            print(f"   {view}: {path}")


if __name__ == "__main__":
    main()
