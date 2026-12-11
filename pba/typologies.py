"""Random buildings of a given type: detached houses, townhouse rows, strip malls and shopping plazas.

These samplers use the optional building-type details (porches, front steps, bay windows, garage
doors, units with party walls, shop canopies and sign bands, glazed fronts, courtyard-facing wings).
Like pba.spec.sample_spec they draw proportions and choices at random and keep the first spec that
validates, so the same seed always gives the same building.

    house          1-2 storeys, gable or hip roof; sometimes a garage wing or a side wing; porch, steps,
                   bay window, chimney
    townhouse_row  3-8 terraced houses as one mass with `units`; party walls, stoops, bays, dormers
    strip_mall     a long one-storey row of shops (canopy, sign band), sometimes with a larger anchor store
    plaza_mall     a U of shop wings around a forecourt; the side wings face the courtyard; a glazed
                   entrance block on the main wing

Used for evaluation targets (eval/make_targets.py --layouts house,...) and by the towns project.
"""

from __future__ import annotations

import random

from .spec import BuildingSpec, validate_spec

TYPOLOGIES = ("house", "townhouse_row", "strip_mall", "plaza_mall")
BUILDING_TYPE = {"house": "house", "townhouse_row": "townhouse", "strip_mall": "mall", "plaza_mall": "mall"}

HOUSE_PALETTES = [
    dict(wall="#e8e0d0", roof="#7a3b2e", trim="#ffffff", door="#3f5a3a"),
    dict(wall="#d9cbb0", roof="#4a3b32", trim="#f5f1e8", door="#5a3825"),
    dict(wall="#b9c4c9", roof="#3b3f45", trim="#ffffff", door="#7a2b2b"),
    dict(wall="#efe6c8", roof="#5b4a3c", trim="#ffffff", door="#2f4a6a"),
    dict(wall="#a8664a", roof="#3b2f2a", trim="#efe8da", door="#3a2a20"),
]
TOWNHOUSE_PALETTES = [
    dict(wall="#9c4a32", roof="#3b2f2a", trim="#efe8da", door="#2b2b2b"),
    dict(wall="#b5651d", roof="#4a3b32", trim="#e8dcc8", door="#3a2a20"),
    dict(wall="#d8cfc0", roof="#555555", trim="#ffffff", door="#2f4a6a"),
    dict(wall="#8b4513", roof="#3b2f2a", trim="#d8c8a8", door="#1f3a2a"),
]
MALL_PALETTES = [
    dict(wall="#d8cfc0", roof="#555555", trim="#8a2e2e", door="#3a3a3a"),
    dict(wall="#e6e1d6", roof="#4a4a4a", trim="#2f5d7c", door="#3a3a3a"),
    dict(wall="#c9b79c", roof="#5a5a5a", trim="#3c6b3c", door="#2b2b2b"),
    dict(wall="#efece6", roof="#606060", trim="#b5651d", door="#333333"),
]


# finishes by type: (wall, roof) options. sample_finish draws from these with its OWN rng, so the
# typology samplers (and every seed's building) stay as they were.
FINISHES = {
    "house": [("siding", "shingle"), ("siding", "shingle"), ("brick", "shingle"), ("stucco", "tile"), ("brick", "slate")],
    "townhouse": [("brick", "slate"), ("brick", "slate"), ("brick", "tile"), ("stucco", "slate"), ("stone", "slate")],
    "mall": [("concrete", "membrane"), ("stucco", "membrane"), ("brick", "membrane"), ("concrete", "metal")],
    "generic": [("brick", "tile"), ("stone", "slate"), ("stucco", "tile"), ("concrete", "membrane")],
}


def sample_finish(rng: random.Random, building_type: str = "generic", weathering: str = "lived_in") -> dict:
    """A plausible finish for a building type, e.g. {"wall": "siding", "roof": "shingle", "weathering": ...}."""
    wall, roof = rng.choice(FINISHES.get(building_type, FINISHES["generic"]))
    return {"wall": wall, "roof": roof, "weathering": weathering}


def _r(rng: random.Random, a: float, b: float, nd: int = 1) -> float:
    return round(rng.uniform(a, b), nd)


def _palette(rng: random.Random, options: list[dict]) -> dict:
    return {**rng.choice(options), "window": "#2e3b4e"}


def _facade(n: int, ww: float, wh: float, sill: float = 0.8, **flags) -> dict:
    return {"windows_per_floor": n, "window_width": ww, "window_height": wh, "window_sill_height": sill, **flags}


# ------------------------------------------------------------------ houses
def _house(rng: random.Random) -> dict:
    gfh, fh = _r(rng, 3.0, 3.3, 2), _r(rng, 2.7, 3.0, 2)
    w, d = _r(rng, 8.0, 13.0), _r(rng, 7.0, 10.5)
    floors = rng.choice([1, 2, 2, 2])
    rtype = rng.choice(["gable", "gable", "hip"])
    axis = rng.choice(["x", "x", "y"])
    rh = _r(rng, 0.3 * min(w, d), min(4.5, 0.5 * min(w, d)), 2)
    main = dict(name="main", width=w, depth=d, num_floors=floors, roof=dict(type=rtype, height=rh, ridge_axis=axis))
    ww, wh = _r(rng, 0.9, 1.3, 2), _r(rng, 1.1, min(1.6, fh - 1.1), 2)
    n = rng.randint(2, 4) if w < 11 else rng.randint(3, 5)
    bay = rng.random() < 0.35
    porch = rng.random() < 0.5
    door_pos = rng.choice(["left", "right"]) if bay or rng.random() < 0.3 else "centre"
    det = dict(
        facade=_facade(n, ww, wh),
        has_door=True, door_width=_r(rng, 0.9, 1.2, 2), door_height=_r(rng, 2.0, 2.3, 2), door_position=door_pos,
        front_steps=rng.choice([0, 0, 1, 2, 3]),
        porch=dict(depth=_r(rng, 1.8, 2.6), width_fraction=_r(rng, 0.35, 0.9, 2), posts=rng.randint(2, 4)) if porch else None,
        bay_windows=1 if bay else 0,
        chimneys=1 if rng.random() < 0.6 else 0,
        dormers=rng.randint(1, 3) if floors == 1 and rh >= 2.5 and rng.random() < 0.6 else 0,
    )
    masses, details = [main], [det]
    extra = rng.choice(["none", "none", "garage", "garage", "wing"])
    side = rng.choice([-1, 1])
    if extra == "garage":
        gw, gd = _r(rng, 4.0, 6.5), _r(rng, 6.0, min(d, 8.0))
        masses.append(dict(name="garage", x=round(side * (w / 2 + gw / 2), 2), y=round((gd - d) / 2 + _r(rng, 0.0, 1.5), 2),
                           width=gw, depth=gd, num_floors=1,
                           roof=dict(type="gable", height=_r(rng, 1.3, min(2.4, 0.4 * gw), 2), ridge_axis="y")))
        details.append(dict(facade=_facade(0, ww, wh), garage_door=True))
    elif extra == "wing":
        ew, ed = _r(rng, 4.5, 0.6 * w), _r(rng, 5.0, d + 3.0)
        ef = rng.choice([1, floors])
        masses.append(dict(name="side wing", x=round(side * (w / 2 + ew / 2 - 0.5), 2), y=round((ed - d) / 2 - _r(rng, 0.0, 2.5), 2),
                           width=ew, depth=ed, num_floors=ef,
                           roof=dict(type=rtype, height=_r(rng, 0.3 * min(ew, ed), 0.5 * min(ew, ed), 2),
                                     ridge_axis="y")))
        details.append(dict(facade=_facade(rng.randint(1, 2), ww, wh), chimneys=0))
    return dict(building_type="house", ground_floor_height=gfh, floor_height=fh,
                palette=_palette(rng, HOUSE_PALETTES), masses=masses, details=details)


# ------------------------------------------------------------------ townhouse rows
def _townhouse_row(rng: random.Random) -> dict:
    gfh, fh = _r(rng, 3.0, 3.4, 2), _r(rng, 2.9, 3.2, 2)
    units = rng.randint(3, 8)
    uw = _r(rng, 5.0, min(7.5, 60.0 / units))
    w, d = round(units * uw, 1), _r(rng, 9.0, 13.0)
    floors = rng.randint(2, 4)
    rtype = rng.choice(["flat", "gable", "mansard", "mansard"])
    roof = (dict(type="flat", parapet_height=_r(rng, 0.5, 1.0, 2)) if rtype == "flat" else
            dict(type=rtype, height=_r(rng, 2.0, min(3.5, 0.35 * d), 2), ridge_axis="x"))
    per = rng.choice([2, 2, 3]) if uw >= 6.0 else 2
    ww, wh = _r(rng, 0.9, min(1.2, 0.85 * uw / per - 0.05), 2), _r(rng, 1.3, min(1.8, fh - 1.0), 2)
    bay = rng.random() < 0.45
    steps = rng.choice([0, 2, 3, 4, 5])
    det = dict(
        facade=_facade(per * units, ww, wh, cornice=rng.random() < 0.5, floor_bands=rng.random() < 0.25),
        units=units, party_walls=True,
        has_door=True, door_width=_r(rng, 0.9, 1.1, 2), door_height=_r(rng, 2.1, 2.4, 2),
        door_position=rng.choice(["left", "right"]) if bay or rng.random() < 0.6 else "centre",
        front_steps=steps, bay_windows=1 if bay else 0, bay_full_height=bay and rng.random() < 0.5,
        porch=(dict(depth=_r(rng, 1.4, 2.0), width_fraction=_r(rng, 0.3, 0.5, 2), posts=2)
               if not bay and rng.random() < 0.2 else None),
        dormers=min(units, 8) if rtype != "flat" and rng.random() < 0.6 else 0,
        chimneys=min(4, max(1, units // 2)) if rtype != "flat" else 0,
    )
    return dict(building_type="townhouse", ground_floor_height=gfh, floor_height=fh,
                palette=_palette(rng, TOWNHOUSE_PALETTES), masses=[dict(name="row", width=w, depth=d, num_floors=floors,
                                                                        roof=roof)], details=[det])


# ------------------------------------------------------------------ malls
def _shops(rng: random.Random, units: int, uw: float, canopy: bool, **more) -> dict:
    ww = _r(rng, 1.5, min(3.0, 0.8 * uw), 2)
    return dict(facade=_facade(units, ww, 1.4, storefront=True, sign_band=True, canopy=canopy),
                units=units, has_door=True, door_width=_r(rng, 1.4, min(2.0, 0.4 * uw), 2),
                door_height=_r(rng, 2.2, 2.5, 2), **more)


def _strip_mall(rng: random.Random) -> dict:
    gfh = _r(rng, 4.2, 5.5, 2)
    units = rng.randint(4, 10)
    uw = _r(rng, 6.0, min(10.0, 58.0 / units))
    w, d = round(units * uw, 1), _r(rng, 14.0, 22.0)
    canopy = rng.random() < 0.7
    masses = [dict(name="shops", width=w, depth=d, num_floors=1, roof=dict(type="flat", parapet_height=_r(rng, 0.8, 1.5, 2)))]
    details = [_shops(rng, units, uw, canopy, rooftop_units=rng.randint(1, 4))]
    if rng.random() < 0.5:
        aw, ad = _r(rng, 12.0, min(22.0, 98.0 - w)), round(d * rng.uniform(1.1, 1.4), 1)
        side = rng.choice([-1, 1])
        masses.append(dict(name="anchor", x=round(side * (w / 2 + aw / 2), 2), y=round((ad - d) / 2, 2), width=aw,
                           depth=min(ad, 40.0), num_floors=1, roof=dict(type="flat", parapet_height=_r(rng, 1.2, 1.5, 2))))
        glazed = rng.random() < 0.5
        details.append(dict(facade=_facade(2 if glazed else 3, _r(rng, 2.0, 3.0, 2), 1.4, storefront=not glazed,
                                           sign_band=not glazed, curtain_wall=glazed, canopy=canopy),
                            has_door=True, door_width=_r(rng, 2.4, 3.6, 2), door_height=_r(rng, 2.4, 2.8, 2),
                            rooftop_units=rng.randint(1, 3)))
    return dict(building_type="mall", ground_floor_height=gfh, floor_height=_r(rng, 3.5, 4.2, 2),
                palette=_palette(rng, MALL_PALETTES), masses=masses, details=details)


def _plaza_mall(rng: random.Random) -> dict:
    gfh, fh = _r(rng, 4.2, 5.0, 2), _r(rng, 3.6, 4.2, 2)
    W, D = _r(rng, 36.0, 56.0), _r(rng, 12.0, 18.0)
    floors = rng.choice([1, 2])
    canopy = rng.random() < 0.8
    bu = rng.randint(4, 7)
    masses = [dict(name="main wing", width=W, depth=D, num_floors=floors,
                   roof=dict(type="flat", parapet_height=_r(rng, 0.8, 1.4, 2)))]
    details = [_shops(rng, bu, W / bu, canopy, rooftop_units=rng.randint(2, 5))]
    sw, sd = _r(rng, 10.0, 14.0), _r(rng, 18.0, 28.0)
    su = rng.randint(3, max(3, min(6, int(sd // 4.5))))
    for name, side, face in (("left wing", -1, "right"), ("right wing", 1, "left")):
        masses.append(dict(name=name, x=round(side * (W / 2 - sw / 2), 2), y=round(-D / 2 - sd / 2 + 0.5, 2),
                           width=sw, depth=sd, num_floors=1,
                           roof=dict(type="flat", parapet_height=masses[0]["roof"]["parapet_height"])))
        details.append(_shops(rng, su, sd / su, canopy, facade_side=face))
    if rng.random() < 0.8 and W - 2 * sw - 4.0 >= 10.0:
        ew, ed = _r(rng, 10.0, min(16.0, W - 2 * sw - 4.0)), _r(rng, 4.0, 6.0)
        masses.append(dict(name="entrance", width=ew, depth=ed, y=round(-D / 2 - ed / 2 + 0.5, 2), num_floors=floors + 1,
                           roof=dict(type="flat", parapet_height=0.6)))
        details.append(dict(facade=_facade(rng.randint(3, min(5, int(0.85 * ew / 2.0))), 2.0, 1.6, curtain_wall=True, storefront=rng.random() < 0.5),
                            has_door=True, door_width=_r(rng, 3.0, 4.0, 2), door_height=_r(rng, 2.6, 3.0, 2)))
    return dict(building_type="mall", ground_floor_height=gfh, floor_height=fh,
                palette=_palette(rng, MALL_PALETTES), masses=masses, details=details)


_SAMPLERS = {"house": _house, "townhouse_row": _townhouse_row, "strip_mall": _strip_mall, "plaza_mall": _plaza_mall}


def sample_typology(rng: random.Random, kind: str) -> BuildingSpec:
    """A random valid building of one type (rejection sampling, deterministic for a given rng state)."""
    if kind not in _SAMPLERS:
        raise ValueError(f"unknown building type {kind!r}: use one of {TYPOLOGIES}")
    last: list[str] = []
    for _ in range(500):
        spec, last = validate_spec(_SAMPLERS[kind](rng))
        if spec is not None:
            return spec
    raise RuntimeError(f"could not sample a valid {kind}: {last[:3]}")
