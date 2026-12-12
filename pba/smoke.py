"""Check that Blender builds and renders correctly, with no LLM involved.

    python -m pba.smoke                 # full detail
    python -m pba.smoke --massing-only  # what the massing stage sees

Renders four example buildings into workspace/runs/smoke_*/ that between them use
every feature: wings, a podium tower, setback tiers, all four roof types,
storefronts, cornices, floor bands, pilasters, balconies, dormers, chimneys and
rooftop units. Then four building types (TYPE_EXAMPLES) that use the newer details:
porches, front steps, bay windows, garage doors, units with party walls, shop canopies and
sign bands, glazed fronts, and wings whose facade faces a courtyard. Then the shaped footprints
(SHAPE_EXAMPLES): chamfered and rounded corners, polygons, circles and a courtyard block, with
hip roofs round polygons, a dome and a spire.
Open the PNGs to confirm the geometry looks right.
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


# Building types made from the newer, optional details (all off by default)
TYPE_EXAMPLES = {
    "house": {
        "ground_floor_height": 3.0, "floor_height": 2.8,
        "palette": {"wall": "#e8e0d0", "roof": "#7a3b2e", "trim": "#ffffff"},
        "masses": [
            {"name": "main", "width": 11, "depth": 9, "num_floors": 2,
             "roof": {"type": "gable", "height": 3.2, "ridge_axis": "x"}},
            {"name": "garage", "x": 7.5, "y": 0.5, "width": 4.5, "depth": 7, "num_floors": 1,
             "roof": {"type": "gable", "height": 1.8, "ridge_axis": "y"}},
        ],
        "details": [
            {"facade": facade(3), "has_door": True, "door_width": 1.0, "door_height": 2.2, "door_position": "left",
             "porch": {"depth": 2.2, "width_fraction": 0.45, "posts": 3}, "front_steps": 2, "bay_windows": 1,
             "chimneys": 1},
            {"facade": facade(0), "garage_door": True},
        ],
    },
    "townhouse_row": {
        "ground_floor_height": 3.2, "floor_height": 3.0,
        "palette": {"wall": "#9c4a32", "roof": "#3b2f2a", "trim": "#efe8da"},
        "masses": [{"name": "row", "width": 36, "depth": 11, "num_floors": 3, "roof": {"type": "mansard", "height": 2.6}}],
        "details": [
            {"facade": facade(12, cornice=True), "units": 6, "party_walls": True, "has_door": True, "door_width": 1.0,
             "door_height": 2.3, "door_position": "left", "front_steps": 4, "bay_windows": 1, "bay_full_height": True,
             "dormers": 6, "chimneys": 3},
        ],
    },
    "strip_mall": {
        "ground_floor_height": 5.0, "floor_height": 3.5,
        "palette": {"wall": "#d8cfc0", "roof": "#555555", "trim": "#8a2e2e"},
        "masses": [
            {"name": "shops", "width": 48, "depth": 18, "num_floors": 1, "roof": {"type": "flat", "parapet_height": 1.2}},
            {"name": "anchor", "x": 31, "y": 2, "width": 14, "depth": 22, "num_floors": 1,
             "roof": {"type": "flat", "parapet_height": 1.5}},
        ],
        "details": [
            {"facade": facade(8, w=3.0, storefront=True, sign_band=True, canopy=True), "units": 8, "has_door": True,
             "door_width": 1.8, "door_height": 2.4, "rooftop_units": 3},
            {"facade": facade(2, w=3.0, curtain_wall=True, canopy=True), "has_door": True, "door_width": 3.0,
             "door_height": 2.8},
        ],
    },
    "plaza_mall": {
        "ground_floor_height": 4.5, "floor_height": 4.0,
        "palette": {"wall": "#e6e1d6", "roof": "#4a4a4a", "trim": "#2f5d7c"},
        "masses": [
            {"name": "back wing", "y": 8, "width": 50, "depth": 16, "num_floors": 2,
             "roof": {"type": "flat", "parapet_height": 1.0}},
            {"name": "left wing", "x": -19, "y": -12, "width": 12, "depth": 24, "num_floors": 1,
             "roof": {"type": "flat", "parapet_height": 1.0}},
            {"name": "right wing", "x": 19, "y": -12, "width": 12, "depth": 24, "num_floors": 1,
             "roof": {"type": "flat", "parapet_height": 1.0}},
            {"name": "entrance", "y": -1.5, "width": 14, "depth": 4, "num_floors": 3,
             "roof": {"type": "flat", "parapet_height": 0.6}},
        ],
        "details": [
            {"facade": facade(10, w=2.5, storefront=True, sign_band=True, canopy=True), "units": 5, "rooftop_units": 4},
            {"facade": facade(6, w=2.5, storefront=True, sign_band=True, canopy=True), "units": 6, "has_door": True,
             "door_width": 1.6, "door_height": 2.4, "facade_side": "right"},
            {"facade": facade(6, w=2.5, storefront=True, sign_band=True, canopy=True), "units": 6, "has_door": True,
             "door_width": 1.6, "door_height": 2.4, "facade_side": "left"},
            {"facade": facade(4, w=2.0, curtain_wall=True, storefront=True), "has_door": True, "door_width": 3.6,
             "door_height": 3.0},
        ],
    },
}


SHAPE_EXAMPLES = {
    "corner_block": {   # rounded front corners, shops below, with a round corner tower
        "palette": {"wall": "#d8c3a5", "roof": "#5b5b5b", "trim": "#f4efe4"},
        "masses": [
            {"name": "main", "width": 24, "depth": 14, "num_floors": 4,
             "shape": {"kind": "rounded", "corner": 0.35, "corners": "front"}, "roof": {"type": "flat"}},
            {"name": "corner tower", "x": 12, "y": -7, "width": 8, "depth": 8, "num_floors": 6,
             "shape": {"kind": "circle"}, "roof": {"type": "flat", "parapet_height": 0.9}},
        ],
        "details": [
            {"facade": facade(6, storefront=True, cornice=True, floor_bands=True), "units": 3, "has_door": True},
            {"facade": facade(4, w=0.8, cornice=True)},
        ],
    },
    "octagon_pavilion": {
        "palette": {"wall": "#e9e4d8", "roof": "#3f4a52", "trim": "#ffffff", "door": "#2d4a3e"},
        "masses": [
            {"name": "pavilion", "width": 14, "depth": 14, "num_floors": 2, "shape": {"kind": "polygon", "sides": 8},
             "roof": {"type": "flat", "parapet_height": 0.8}},
        ],
        "details": [
            {"facade": facade(2, w=1.4, h=1.8, cornice=True, pilasters=True), "has_door": True, "front_steps": 3},
        ],
    },
    "courtyard_block": {
        "palette": {"wall": "#b5651d", "roof": "#4a3b32", "trim": "#e8dcc8"},
        "masses": [
            {"name": "block", "width": 34, "depth": 26, "num_floors": 5,
             "shape": {"kind": "courtyard", "court": 0.45}, "roof": {"type": "flat", "parapet_height": 0.6}},
            {"name": "stair tower", "x": 0, "y": 10, "width": 5, "depth": 5, "num_floors": 2, "on_top_of": 0,
             "shape": {"kind": "chamfered", "corner": 0.25}, "roof": {"type": "flat", "parapet_height": 0.4}},
        ],
        "details": [
            {"facade": facade(10, cornice=True, floor_bands=True), "has_door": True, "door_width": 2.4, "chimneys": 2},
            {"facade": facade(1)},
        ],
    },
    "domed_rotunda": {   # a round hall with a dome, entered through a rectangular front block
        "palette": {"wall": "#ece6da", "roof": "#5e7f73", "trim": "#ffffff"},
        "masses": [
            {"name": "rotunda", "y": 4, "width": 18, "depth": 18, "num_floors": 2, "shape": {"kind": "circle"},
             "roof": {"type": "dome", "height": 8}},
            {"name": "entrance", "y": -6.5, "width": 10, "depth": 5, "num_floors": 2,
             "roof": {"type": "flat", "parapet_height": 0.8}},
        ],
        "details": [
            {"facade": facade(5, w=1.0, h=1.8, cornice=True)},
            {"facade": facade(2, h=1.8, cornice=True), "has_door": True, "door_width": 2.0, "door_height": 2.8},
        ],
    },
    "chapel": {          # a nave with a gable roof, an octagonal tower with a spire, an apse with a dome
        "palette": {"wall": "#d9d2c3", "roof": "#4b4f58", "trim": "#f2efe6", "door": "#5a3825"},
        "masses": [
            {"name": "nave", "y": 4.5, "width": 12, "depth": 22, "num_floors": 2,
             "roof": {"type": "gable", "height": 5.0, "ridge_axis": "y"}},
            {"name": "tower", "y": -9.0, "width": 6, "depth": 6, "num_floors": 5,
             "shape": {"kind": "polygon", "sides": 8}, "roof": {"type": "spire", "height": 9.5}},
            {"name": "apse", "y": 16.0, "width": 8, "depth": 8, "num_floors": 1, "shape": {"kind": "polygon", "sides": 6},
             "roof": {"type": "hip", "height": 2.5}},
        ],
        "details": [
            {"facade": facade(3, w=1.0, h=1.6)},
            {"facade": facade(1, w=0.8, h=1.4), "has_door": True, "door_width": 1.1, "door_height": 2.6},
            {"facade": facade(1, w=0.8, h=1.6)},
        ],
    },
}


COLUMN_EXAMPLES = {
    "town_hall": {       # a classical portico rising through two storeys, under a pediment
        "palette": {"wall": "#e4dccb", "roof": "#5b5b5b", "trim": "#ffffff", "door": "#4a3524"},
        "masses": [{"name": "hall", "width": 26, "depth": 16, "num_floors": 2, "roof": {"type": "hip", "height": 4.0}}],
        "details": [{"facade": facade(7, h=1.8, cornice=True), "has_door": True, "door_width": 2.0, "door_height": 2.8,
                     "front_steps": 3, "portico": {"columns": 6, "style": "classical", "storeys": 2,
                                                   "width_fraction": 0.55, "depth": 3.5}}],
    },
    "arcade_street": {   # shops behind a colonnade, oriels above
        "palette": {"wall": "#c9a27e", "roof": "#4a4a4a", "trim": "#efe6d6"},
        "masses": [{"name": "block", "width": 24, "depth": 12, "num_floors": 4, "roof": {"type": "flat"}}],
        "details": [{"facade": facade(6, storefront=True, cornice=True), "units": 3, "has_door": True, "door_position": "left",
                     "colonnade": "square", "bay_windows": 1, "bay_start_floor": 1, "bay_full_height": True,
                     "bay_shape": "box"}],
    },
    "bay_house": {       # round bays rising through both storeys, a small flat-topped portico
        "palette": {"wall": "#a9b8c2", "roof": "#34495e", "trim": "#f5f5f5"},
        "masses": [{"name": "house", "width": 13, "depth": 10, "num_floors": 2, "roof": {"type": "gable", "height": 3.5}}],
        "details": [{"facade": facade(3), "has_door": True, "door_position": "left", "bay_windows": 1,
                     "bay_shape": "round", "bay_full_height": True,
                     "portico": {"columns": 2, "style": "square", "pediment": False, "width_fraction": 0.35, "depth": 1.8}}],
    },
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--massing-only", action="store_true")
    args = p.parse_args()
    runner = BlenderRunner(Path("workspace"))
    for name, data in {**EXAMPLES, **TYPE_EXAMPLES, **SHAPE_EXAMPLES, **COLUMN_EXAMPLES}.items():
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
