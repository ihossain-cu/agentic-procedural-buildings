"""Random buildings with shaped footprints, domes, spires and porticos (version 12), for tests and the
offline shape benchmark (eval/shaped.py).

    from pba.shaped import SHAPED_LAYOUTS, sample_shaped
    spec = sample_shaped(random.Random(0), "rotunda")

    rotunda           a circular hall (dome, cone or flat roof), sometimes with a rectangular entrance block
    pavilion          a hexagonal or octagonal pavilion: pyramid (hip), dome or flat roof
    courtyard         a courtyard block, flat or hipped round the court
    chamfered_block   a block with chamfered or rounded corners (all, or the front two), flat or hip
    corner_tower      a rectangular block with a round or polygonal tower at a front corner (spire, dome or flat)
    chapel            a gable-roofed nave with a polygonal tower and spire in front

These kinds are kept apart from spec.LAYOUTS, so the benchmark targets and every older seed of
spec.sample_spec stay exactly as they were. spec.sample_spec(rng, kind) accepts these kinds too.
"""

from __future__ import annotations

import random

from .spec import PALETTES, BuildingSpec, validate_spec

SHAPED_LAYOUTS = ("rotunda", "pavilion", "courtyard", "chamfered_block", "corner_tower", "chapel")


def _r(rng: random.Random, a: float, b: float, nd: int = 1) -> float:
    return round(rng.uniform(a, b), nd)


def _facade(rng: random.Random, n: int, ww: float | None = None, **flags) -> dict:
    return {"windows_per_floor": n, "window_width": ww if ww is not None else _r(rng, 0.9, 1.4, 2),
            "window_height": _r(rng, 1.3, 1.8, 2), "window_sill_height": 0.9,
            "cornice": rng.random() < 0.5, "floor_bands": rng.random() < 0.3, **flags}


def _dome(rng: random.Random, s: float) -> dict:
    profile = rng.choice(["round", "round", "onion", "pointed"])
    return {"type": "dome", "height": _r(rng, 0.35 * s, min(0.7 * s, 10.0)), "profile": None if profile == "round" else profile}


def _rotunda(rng):
    s = _r(rng, 12, 24)
    floors = rng.randint(1, 3)
    roof = rng.choice([_dome(rng, s), _dome(rng, s), {"type": "hip", "height": _r(rng, 0.2 * s, 0.4 * s)},
                       {"type": "flat", "parapet_height": _r(rng, 0.4, 1.0, 2)}])
    masses = [{"name": "rotunda", "width": s, "depth": s, "num_floors": floors, "shape": {"kind": "circle"}, "roof": roof}]
    details = [{"facade": _facade(rng, rng.randint(3, 6), ww=min(1.0, 0.1 * s))}]
    if rng.random() < 0.6:          # an entrance block in front, carrying the door (and maybe a portico)
        ew, ed = _r(rng, 0.45 * s, 0.7 * s), _r(rng, 4, 7)
        masses.append({"name": "entrance", "y": round(-s / 2 + 1.0 - ed / 2, 2), "width": ew, "depth": ed,
                       "num_floors": floors, "roof": {"type": "flat", "parapet_height": 0.8}})
        det = {"facade": _facade(rng, 2), "has_door": True, "door_width": _r(rng, 1.4, 2.2, 2), "door_height": 2.6}
        if rng.random() < 0.4:
            det["portico"] = {"columns": 4, "style": rng.choice(["round", "classical"]), "width_fraction": 0.8}
        details.append(det)
    return masses, details


def _pavilion(rng):
    s = _r(rng, 10, 18)
    sides = rng.choice([6, 8, 8])
    roof = rng.choice([{"type": "hip", "height": _r(rng, 0.2 * s, 0.45 * s)}, _dome(rng, s),
                       {"type": "flat", "parapet_height": _r(rng, 0.4, 1.0, 2)}])
    det = {"facade": _facade(rng, rng.choice([1, 2]), ww=1.0, pilasters=rng.random() < 0.3), "has_door": True,
           "door_width": 1.2, "door_height": 2.5, "front_steps": rng.choice([0, 2, 3])}
    return ([{"name": "pavilion", "width": s, "depth": s, "num_floors": rng.randint(1, 2),
              "shape": {"kind": "polygon", "sides": sides}, "roof": roof}], [det])


def _courtyard(rng):
    w, d = _r(rng, 26, 42), _r(rng, 22, 34)
    roof = rng.choice([{"type": "flat", "parapet_height": _r(rng, 0.4, 1.0, 2)}, {"type": "hip", "height": _r(rng, 2.5, 4.5)}])
    det = {"facade": _facade(rng, rng.randint(6, 12)), "has_door": True, "door_width": _r(rng, 1.6, 2.6, 2),
           "chimneys": rng.randint(0, 2)}
    return ([{"name": "block", "width": w, "depth": d, "num_floors": rng.randint(3, 6),
              "shape": {"kind": "courtyard", "court": _r(rng, 0.35, 0.6, 2)}, "roof": roof}], [det])


def _chamfered_block(rng):
    w, d = _r(rng, 16, 32), _r(rng, 12, 20)
    kind = rng.choice(["chamfered", "rounded"])
    roof = rng.choice([{"type": "flat", "parapet_height": _r(rng, 0.4, 1.0, 2)}, {"type": "hip", "height": _r(rng, 2.5, 5.0)}])
    det = {"facade": _facade(rng, rng.randint(3, 8), storefront=rng.random() < 0.3), "has_door": True}
    return ([{"name": "block", "width": w, "depth": d, "num_floors": rng.randint(3, 8),
              "shape": {"kind": kind, "corner": _r(rng, 0.15, 0.4, 2), "corners": rng.choice(["all", "front"])},
              "roof": roof}], [det])


def _corner_tower(rng):
    w, d = _r(rng, 18, 30), _r(rng, 10, 16)
    n = rng.randint(2, 5)
    t = _r(rng, 6, 9)
    side = rng.choice([-1, 1])
    tshape = rng.choice([{"kind": "circle"}, {"kind": "polygon", "sides": rng.choice([6, 8])}])
    troof = rng.choice([{"type": "spire", "height": _r(rng, 1.0 * t, 10.0)}, _dome(rng, t),
                        {"type": "flat", "parapet_height": 0.8}])
    masses = [{"name": "main", "width": w, "depth": d, "num_floors": n,
               "roof": rng.choice([{"type": "flat", "parapet_height": 0.6}, {"type": "hip", "height": _r(rng, 2.5, 4.5)}])},
              {"name": "corner tower", "x": round(side * w / 2, 2), "y": round(-d / 2, 2), "width": t, "depth": t,
               "num_floors": n + rng.randint(1, 3), "shape": tshape, "roof": troof}]
    details = [{"facade": _facade(rng, rng.randint(4, 8)), "has_door": True},
               {"facade": _facade(rng, 3, ww=0.7)}]
    return masses, details


def _chapel(rng):
    w, d = _r(rng, 10, 14), _r(rng, 18, 28)
    t = _r(rng, 5, 7)
    masses = [{"name": "nave", "y": round(d / 2 - 1.0, 2), "width": w, "depth": d, "num_floors": 2,
               "roof": {"type": "gable", "height": _r(rng, 0.35 * w, 0.5 * w), "ridge_axis": "y"}},
              {"name": "tower", "y": round(-t / 2, 2), "width": t, "depth": t, "num_floors": rng.randint(4, 6),
               "shape": {"kind": "polygon", "sides": rng.choice([6, 8])},
               "roof": rng.choice([{"type": "spire", "height": _r(rng, 1.2 * t, 10.0)}, _dome(rng, t)])}]
    details = [{"facade": _facade(rng, rng.randint(2, 4), cornice=False, floor_bands=False)},
               {"facade": _facade(rng, 1, ww=0.8, cornice=False, floor_bands=False), "has_door": True,
                "door_width": 1.1, "door_height": 2.4}]
    return masses, details


_SAMPLERS = {"rotunda": _rotunda, "pavilion": _pavilion, "courtyard": _courtyard,
             "chamfered_block": _chamfered_block, "corner_tower": _corner_tower, "chapel": _chapel}


def sample_shaped(rng: random.Random, kind: str) -> BuildingSpec:
    """A random valid building of one of SHAPED_LAYOUTS (rejection sampling, as spec.sample_spec)."""
    if kind not in _SAMPLERS:
        raise ValueError(f"unknown shaped kind {kind!r}: use one of {SHAPED_LAYOUTS}")
    last: list[str] = []
    for _ in range(500):
        masses, details = _SAMPLERS[kind](rng)
        data = {"ground_floor_height": _r(rng, 3.6, 4.4, 2), "floor_height": _r(rng, 3.0, 3.6, 2),
                "palette": {**rng.choice(PALETTES), "window": "#2e3b4e", "door": "#5a3825"},
                "masses": masses, "details": details}
        spec, last = validate_spec(data)
        if spec is not None:
            return spec
    raise RuntimeError(f"could not sample a valid {kind} building: {last}")
