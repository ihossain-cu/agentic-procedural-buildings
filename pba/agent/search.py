"""Candidate generators for render-and-test search over discrete choices.

Vision-language agents guess roof types and small on/off features unreliably:
seen from the front, a gable with its ridge parallel to the facade looks like a
flat band, and a cornice or a row of balconies barely changes a global image
score. These generators list the alternatives; the search nodes render them
all through the MCP `score_variants` tool and keep whichever matches the
target best. The agents decide the structure, the search settles what can be
checked by rendering.
"""

from __future__ import annotations

import copy
from typing import Callable

from ..spec import validate_spec

Mutation = Callable[[dict], None]


def _visible_roof_masses(spec: dict) -> list[int]:
    """Masses whose roof is visible (nothing stands on them), largest footprint first."""
    covered = {m.get("on_top_of") for m in spec["masses"]}
    idx = [i for i in range(len(spec["masses"])) if i not in covered]
    return sorted(idx, key=lambda i: -spec["masses"][i]["width"] * spec["masses"][i]["depth"])


def _apply(spec: dict, muts: list[Mutation]) -> dict | None:
    out = copy.deepcopy(spec)
    for m in muts:
        m(out)
    parsed, _ = validate_spec(out)
    return parsed.model_dump(mode="json") if parsed is not None else None


def _set_roof(i: int, roof: dict) -> Mutation:
    def f(s: dict) -> None:
        new = {**s["masses"][i]["roof"], **roof}
        if new.get("type") != "dome" and new.get("profile") is not None:
            new["profile"] = None                # a dome's profile does not carry over to other roofs
        s["masses"][i]["roof"] = new
    return f


ROOF_HEIGHT_FRACTIONS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.37, 0.45, 0.55)  # x the smaller footprint side
SPIRE_HEIGHT_FRACTIONS = (0.8, 1.1, 1.5, 2.0)                           # spires are taller than they are wide


def roof_key(roof: dict) -> str:
    """The roof's shape class: its type, plus the ridge direction for gables."""
    return f"gable-{roof['ridge_axis']}" if roof["type"] == "gable" else roof["type"]


def roof_type_candidates(spec: dict, i: int, twins: tuple[int, ...] = ()) -> list[tuple[str, dict]]:
    """Every roof type x ridge direction x a ladder of heights, searched jointly.

    Type and height must be searched together, and each type needs a fine enough height ladder:
    a mansard tried only at a wrong height loses to a hip at the right one. The ladder is a fixed
    fraction of the smaller footprint side (the usual roof proportions), plus the current height.
    `twins` (see wing_twins) get the same roof, so the two wings of a U plan are searched together."""
    m = spec["masses"][i]
    w, d, cur = m["width"], m["depth"], m["roof"]
    s = min(w, d)
    ladder = {round(min(max(f * s, 0.5), 10.0), 2) for f in ROOF_HEIGHT_FRACTIONS}
    if cur["type"] != "flat":
        ladder.add(round(cur["height"], 2))
    heights = sorted(ladder)
    mansard_max = round(0.6 * s - 0.05, 2)
    options = [("flat", {"type": "flat", "height": 0.0,
                         "parapet_height": cur["parapet_height"] if cur["type"] == "flat" else 0.6})]
    for h in heights:
        options += [
            (f"gable, ridge parallel to front, height {h}", {"type": "gable", "height": h, "ridge_axis": "x"}),
            (f"gable, gable end facing front, height {h}", {"type": "gable", "height": h, "ridge_axis": "y"}),
            (f"hip, height {h}", {"type": "hip", "height": h}),
        ]
        if h <= mansard_max:
            options.append((f"mansard, height {h}", {"type": "mansard", "height": h}))
    shape = (m.get("shape") or {}).get("kind", "rect")
    if shape not in ("rect", "courtyard"):
        # Shaped masses (version 12) may also have a dome or a spire. Rectangles never get these offered,
        # so the search on rectangular buildings is unchanged; the dome keeps the planner's profile.
        profile = cur.get("profile") or "round"
        for h in heights:
            options.append((f"{profile} dome, height {h}", {"type": "dome", "height": h, "profile": profile}))
        for h in sorted({round(min(f * s, 10.0), 2) for f in SPIRE_HEIGHT_FRACTIONS} | set(heights)):
            options.append((f"spire, height {h}", {"type": "spire", "height": h}))
    out = []
    for label, roof in options:
        same = (roof["type"] == cur["type"] and abs(roof.get("height", 0.0) - cur["height"]) < 0.05
                and (roof["type"] != "gable" or roof["ridge_axis"] == cur["ridge_axis"]))
        if same:
            continue
        cand = _apply(spec, [_set_roof(k, roof) for k in (i, *twins)])
        if cand is not None:
            out.append((f"{_names(spec, i, twins)} roof -> {label}", cand))
    return out


def _names(spec: dict, i: int, twins: tuple[int, ...] = ()) -> str:
    return " and ".join(f"mass {k} ({spec['masses'][k]['name']})" for k in (i, *twins))


def _span(m: dict, key: str, size: str) -> tuple[float, float]:
    return m[key] - m[size] / 2, m[key] + m[size] / 2


def wing_host(spec: dict, i: int) -> int | None:
    """The earlier ground mass that ground mass i projects forward from, if i is such a wing: i's
    x-extent lies within the host's, its front edge is in front of the host's front, and its back
    edge lies between the host's front and back edges."""
    ms = spec["masses"]
    m = ms[i]
    if i == 0 or m.get("on_top_of") is not None:
        return None
    (ax0, ax1), (af, ab) = _span(m, "x", "width"), _span(m, "y", "depth")
    for j in range(i):
        h = ms[j]
        if h.get("on_top_of") is not None:
            continue
        (hx0, hx1), (hf, hb) = _span(h, "x", "width"), _span(h, "y", "depth")
        if ax0 >= hx0 - 0.3 and ax1 <= hx1 + 0.3 and af < hf - 0.5 and hf - 0.3 <= ab < hb:
            return j
    return None


TWIN_TOLERANCE = 0.2


def wing_twins(spec: dict, i: int) -> tuple[int, ...]:
    """Later masses that mirror wing i across its host's centre line (same size, storeys and y):
    the second wing of a U plan."""
    j = wing_host(spec, i)
    if j is None:
        return ()
    ms, m, cx = spec["masses"], spec["masses"][i], spec["masses"][j]["x"]
    if abs(m["x"] - cx) < 0.25 * m["width"]:
        return ()
    # The planner's two wings are rarely drawn exactly alike, so "the same" allows 20% in size and
    # position; the pair then gets one roof (heights are in metres, so a slightly smaller wing is fine).
    close = lambda a, b: abs(a - b) <= TWIN_TOLERANCE * max(abs(a), abs(b), 1.0)
    return tuple(k for k in range(i + 1, len(ms))
                 if wing_host(spec, k) == j and ms[k]["num_floors"] == m["num_floors"]
                 and close(ms[k]["width"], m["width"]) and close(ms[k]["depth"], m["depth"])
                 and abs(ms[k]["y"] - m["y"]) <= TWIN_TOLERANCE * m["depth"]
                 and abs((ms[k]["x"] - cx) + (m["x"] - cx)) <= TWIN_TOLERANCE * m["width"])


WING_BACK_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)   # wing back edge: this fraction into the host's depth


def wing_depth_candidates(spec: dict, i: int, twins: tuple[int, ...] = ()) -> list[tuple[str, dict]]:
    """Wing i (and its twins) with its back edge moved to a ladder of positions inside the body it
    projects from, its front edge kept.

    The planner tends to draw a wing as only the part it sees in front of the main body (6 m deep
    instead of 14 m). The walls of the hidden part change nothing in the renders, but the wing's roof
    does: a mansard or a gable on a short wing has the wrong proportions, so the roof search picks
    another type to match. Searching the back edge together with the roof lets both be right."""
    j = wing_host(spec, i)
    if j is None:
        return []
    m, h = spec["masses"][i], spec["masses"][j]
    front, back = _span(m, "y", "depth")
    hf, hb = _span(h, "y", "depth")
    out = []
    for f in WING_BACK_FRACTIONS:
        nb = hf + f * (hb - hf) + (0.05 if f == 0 else 0.0)   # f = 0: just touching the host
        if abs(nb - back) < 0.5:
            continue
        d = round(nb - front, 2)

        def mut(s, d=d):
            for k in (i, *twins):
                mk = s["masses"][k]
                fk = mk["y"] - mk["depth"] / 2
                mk["depth"], mk["y"] = d, round(fk + d / 2, 2)
        cand = _apply(spec, [mut])
        if cand is not None:
            out.append((f"{_names(spec, i, twins)} back edge {f:.2f} into mass {j} (depth {d:.2f} m)", cand))
    return out


# Chimneys and rooftop units stick out of the roof outline in the target, but the massing render has
# no details. Scored bare, a flat roof with rooftop units loses to a low pitched roof that covers
# them, and a mansard with chimneys loses to a taller gable. So every roof shape is also scored with
# these attachments, and the shape that matches best with its best attachments wins.
ATTACHMENTS_FLAT = [{"rooftop_units": u, "chimneys": c} for u in range(4) for c in range(3) if u or c]
ATTACHMENTS_PITCHED = [{"rooftop_units": 0, "chimneys": c} for c in (1, 2)]


def roof_attachment_candidates(spec: dict, i: int) -> list[tuple[str, dict]]:
    """The spec with chimneys and/or rooftop units on mass i (everything else unchanged)."""
    m = spec["masses"][i]
    flat = m["roof"]["type"] == "flat" and not any(o.get("on_top_of") == i for o in spec["masses"])
    out = []
    for att in ATTACHMENTS_FLAT if flat else ATTACHMENTS_PITCHED:
        cand = _apply(spec, [lambda s, att=att: s["details"][i].update(att)])
        if cand is not None:
            label = ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in att.items() if v)
            out.append((f"with {label}", cand))
    return out


def strip_attachments(spec: dict) -> dict:
    """Remove the chimneys and rooftop units the roof search added (the massing has no details)."""
    out = copy.deepcopy(spec)
    for d in out["details"]:
        d["chimneys"], d["rooftop_units"] = 0, 0
    return out


def mirrored_wing_candidates(spec: dict) -> list[tuple[str, dict]]:
    """For each off-centre ground wing with nothing at its mirror position across the main body,
    the spec with a mirrored copy added (same size, storeys and roof).

    Two identical wings of a U plan stand in front of the main body at both ends. Seen from the
    front they add nothing to the outline, so the planner sometimes models only one of them; the
    three-quarter view and the colours show whether the second one is there."""
    ms = spec["masses"]
    if len(ms) >= 6:
        return []
    main = ms[0]
    out = []
    for i, m in enumerate(ms[1:], start=1):
        if m.get("on_top_of") is not None or abs(m["x"] - main["x"]) < 0.25 * m["width"]:
            continue
        mx = round(2 * main["x"] - m["x"], 2)
        taken = any(o.get("on_top_of") is None and abs(o["x"] - mx) < 0.5 * m["width"]
                    and abs(o["y"] - m["y"]) < 0.5 * m["depth"] for o in ms)
        if taken:
            continue
        side = "left" if mx < main["x"] else "right"
        name = f"{side} wing" if f"{side} wing" not in {o["name"] for o in ms} else f"{side} wing 2"
        wing = {**copy.deepcopy(m), "name": name, "x": mx}

        def add(s, wing=wing, i=i):
            s["masses"].append(wing)
            s["details"].append(copy.deepcopy(s["details"][i]))
        cand = _apply(spec, [add])
        if cand is not None:
            out.append((f"add {name} mirroring mass {i} ({m['name']}) at x {mx}", cand))
    return out


U_WING_WIDTHS = (0.25, 0.33, 0.4)      # x the overall width
U_MAIN_DEPTHS = (0.5, 0.65, 0.8)       # x the overall depth, from the back
U_WING_DEPTHS = (0.5, 0.65, 0.8)       # x the overall depth, from the front


def u_plan_candidates(spec: dict) -> list[tuple[str, dict]]:
    """The building rebuilt as a U plan over the same overall footprint: a main body across the full
    width at the back and two equal wings at both ends reaching the front.

    Seen from the front, a U plan's outline is one wide block, so the planner often draws it as two
    blocks side by side (main body plus one wing). Mirroring that wing does not help: the main body is
    then off-centre and the mirror lands outside the building. These candidates start from the overall
    footprint instead. Offered only for 2-3 ground masses with nothing stacked. Storeys: the main body
    gets the most storeys, the wings those of the front-most mass; roofs and details are copied from
    the largest and the front-most mass (the roof search runs afterwards)."""
    ms = spec["masses"]
    if not 2 <= len(ms) <= 3 or any(m.get("on_top_of") is not None for m in ms):
        return []
    x0, x1 = min(m["x"] - m["width"] / 2 for m in ms), max(m["x"] + m["width"] / 2 for m in ms)
    y0, y1 = min(m["y"] - m["depth"] / 2 for m in ms), max(m["y"] + m["depth"] / 2 for m in ms)
    W, D = x1 - x0, y1 - y0
    big = max(range(len(ms)), key=lambda i: ms[i]["width"] * ms[i]["depth"])
    front = min(range(len(ms)), key=lambda i: ms[i]["y"] - ms[i]["depth"] / 2)
    out = []
    for fw in U_WING_WIDTHS:
        for fm in U_MAIN_DEPTHS:
            for fd in U_WING_DEPTHS:
                if fm + fd < 1.0:   # the wings must reach the main body
                    continue
                main = {**copy.deepcopy(ms[big]), "name": "main", "x": round((x0 + x1) / 2, 2),
                        "width": round(W, 2), "depth": round(fm * D, 2), "y": round(y1 - fm * D / 2, 2),
                        "num_floors": max(m["num_floors"] for m in ms)}
                ww, wd = round(fw * W, 2), round(fd * D, 2)
                wings = [{**copy.deepcopy(ms[front]), "name": name, "x": round(cx, 2), "width": ww,
                          "depth": wd, "y": round(y0 + wd / 2, 2)}
                         for name, cx in (("left wing", x0 + ww / 2), ("right wing", x1 - ww / 2))]

                def rebuild(s, main=main, wings=wings):
                    s["masses"] = [main] + wings
                    s["details"] = [copy.deepcopy(s["details"][big])] + [copy.deepcopy(s["details"][front])
                                                                         for _ in wings]
                cand = _apply(spec, [rebuild])
                if cand is not None:
                    out.append((f"rebuild as a U plan (wings {fw:.2f} of the width and {fd:.2f} of the depth, "
                                f"main body {fm:.2f} of the depth)", cand))
    return out


def flat_roofs(spec: dict) -> dict:
    """The spec with every roof flat (parapets kept where the roof was already flat)."""
    out = copy.deepcopy(spec)
    for m in out["masses"]:
        if m["roof"]["type"] != "flat":
            m["roof"] = {**m["roof"], "type": "flat", "height": 0.0, "parapet_height": 0.6}
            if m["roof"].get("profile") is not None:
                m["roof"]["profile"] = None          # a dome's profile is not allowed on a flat roof
    return out


CORNER_FRACTIONS = (0.1, 0.2, 0.3, 0.4)
COURT_FRACTIONS = (0.35, 0.45, 0.55, 0.65)
POLYGON_SIDES = (5, 6, 8, 12)


def _set_shape(i: int, shape: dict | None) -> Mutation:
    def f(s: dict) -> None:
        s["masses"][i]["shape"] = shape
    return f


def cue_shapes(spec: dict, i: int, stretches: list[dict]) -> list[tuple[str, dict]]:
    """Outlines to try on a RECTANGULAR mass where the measured wall directions (measure.wall_directions)
    show walls that are not square to the front: a cut corner -> chamfered corners or a polygon with
    the side counts that fit the angle; several straight walls -> those polygons and chamfered corners;
    a curve -> rounded corners or a circle. Gable and mansard roofs, which shaped masses cannot take,
    become hips of the same height. The proportions start at the defaults; shape_candidates then
    measures them once the kind is set."""
    m = spec["masses"][i]
    if (m.get("shape") or {}).get("kind", "rect") != "rect" or not stretches:
        return []
    opts: list[tuple[str, dict]] = []

    def add(label: str, shape: dict) -> None:
        if all(label != o[0] for o in opts):
            opts.append((label, shape))
    for st in stretches:
        sides = [n for n in st.get("sides") or [] if n in POLYGON_SIDES] or ([8] if st["reading"] == "facets" else [])
        if st["reading"] in ("cut", "facets"):
            for corners in ("front", "all"):
                add(f"chamfered {corners} corners", {"kind": "chamfered", "corners": corners})
            for n in sides:
                add(f"polygon, {n} sides", {"kind": "polygon", "sides": n})
        else:
            for corners in ("front", "all"):
                add(f"rounded {corners} corners", {"kind": "rounded", "corners": corners})
            add("circle", {"kind": "circle"})
    roof = None
    if m["roof"]["type"] in ("gable", "mansard"):
        roof = {"type": "hip"}
    out = []
    for label, shape in opts:
        full = {"corner": 0.2, "corners": "all", "sides": 8, "court": 0.5, **shape}
        muts = [_set_shape(i, full)] + ([_set_roof(i, roof)] if roof else [])
        cand = _apply(spec, muts)
        if cand is not None:
            out.append((f"mass {i} ({m['name']}) shape -> {label} (measured walls)"
                        + (" with a hip roof" if roof else ""), cand))
    return out


def cue_masses(spec: dict, stretches: list[dict], view: str = "three_quarter", res: int = 512,
               rect_only: bool = True) -> dict[int, list[dict]]:
    """Which rectangular ground mass each measured stretch of angled wall belongs to.

    The masses' footprints are projected with the render camera (camera.camera, framed on the massing
    as rendered) and their x-ranges normalised to the building's outline, as the stretches are. A
    stretch goes to the mass in front (the one whose footprint comes lowest in the image) among those
    whose x-range holds the stretch's middle. With rect_only, only masses still drawn as rectangles are
    returned."""
    if not stretches:
        return {}
    import numpy as np
    from ..camera import camera
    from ..geometry import build_building, transform_point
    from ..spec import BuildingSpec
    b = BuildingSpec.model_validate(spec).massing_only()
    payload = b.build_payload()
    g, _ = build_building(payload)
    placement = payload.get("placement") or {}
    proj = camera(g.bbox(placement), view, res)
    xy = proj(np.array([transform_point(v, placement) for v in g.verts], float))
    x0, x1 = float(xy[:, 0].min()), float(xy[:, 0].max())
    span = max(x1 - x0, 1e-6)
    feet = {}
    for i, m in enumerate(b.masses):
        if m.on_top_of is not None:
            continue
        P = np.array([transform_point((m.x + sx * m.width / 2, m.y + sy * m.depth / 2, 0.0), placement)
                      for sx in (-1, 1) for sy in (-1, 1)], float)
        q = proj(P)
        feet[i] = ((q[:, 0].min() - x0) / span, (q[:, 0].max() - x0) / span, q[:, 1].max())
    out: dict[int, list[dict]] = {}
    for st in stretches:
        mid = (st["x"][0] + st["x"][1]) / 2
        hits = [(f[2], i) for i, f in feet.items() if f[0] - 0.03 <= mid <= f[1] + 0.03]
        if not hits:
            continue
        i = max(hits)[1]
        if not rect_only or (spec["masses"][i].get("shape") or {}).get("kind", "rect") == "rect":
            out.setdefault(i, []).append(st)
    return out


def shape_candidates(spec: dict, i: int, kinds: bool = False, sides: list[int] | None = None) -> list[tuple[str, dict]]:
    """Alternatives to a shaped mass's outline, for the planner's choice of kind to be refined by renders:
    the corner size, which corners, and chamfered <-> rounded for cut corners; the number of sides and
    polygon <-> circle for round plans; the court's size for a courtyard; and a plain rectangle in case
    the planner saw a shape that is not there. Rectangular masses get none, so buildings without shapes
    are searched exactly as before. Invalid candidates (e.g. a dome left on a rectangle) are dropped.
    The kind itself changes only with kinds=True (AgentSettings.shape_kind_search, off by default).
    `sides`, when the measured wall angles fit some side counts (measure.wall_directions), limits the
    polygons tried to those: a 6- and an 8-sided tower differ by only a few pixels in a silhouette."""
    m = spec["masses"][i]
    cur = m.get("shape") or {}
    kind = cur.get("kind", "rect")
    if kind == "rect":
        return []
    opts: list[tuple[str, dict | None]] = [("plain rectangle", None)] if kinds else []
    if kind in ("chamfered", "rounded"):
        for k in (("chamfered", "rounded") if kinds else (kind,)):
            for corners in ("all", "front"):
                for c in CORNER_FRACTIONS:
                    opts.append((f"{k} {corners} corners {c}", {"kind": k, "corner": c, "corners": corners}))
        # a measured angle that fits a polygon, on a roughly square mass: the planner may have read one
        # side of a polygon as a cut corner (version 13 LLM run: a pavilion and a chapel tower)
        if kind == "chamfered" and sides and abs(m["width"] - m["depth"]) <= 0.25 * max(m["width"], m["depth"]):
            opts += [(f"polygon, {n} sides", {"kind": "polygon", "sides": n}) for n in sides]
    elif kind in ("polygon", "circle"):
        if kind == "polygon" or kinds:
            opts += [(f"polygon, {n} sides", {"kind": "polygon", "sides": n}) for n in (sides or POLYGON_SIDES)]
        if kinds:
            opts.append(("circle", {"kind": "circle"}))
    elif kind == "courtyard":
        opts += [(f"courtyard, court {c}", {"kind": "courtyard", "court": c}) for c in COURT_FRACTIONS]
    out = []
    for label, shape in opts:
        full = None if shape is None else {**{"corner": 0.2, "corners": "all", "sides": 8, "court": 0.5}, **shape}
        same = full is None and kind == "rect" or full is not None and all(full.get(k) == cur.get(k) for k in shape)
        if same:
            continue
        cand = _apply(spec, [_set_shape(i, full)])
        if cand is not None:
            out.append((f"mass {i} ({m['name']}) shape -> {label}", cand))
    return out


def _move_edge(i: int, edge: str, delta: float) -> Mutation:
    """Move one edge of mass i's footprint outwards (delta > 0) or inwards, keeping the opposite edge."""
    def f(s: dict) -> None:
        m = s["masses"][i]
        key, size, sign = {"left": ("x", "width", -1), "right": ("x", "width", 1),
                           "front": ("y", "depth", -1), "back": ("y", "depth", 1)}[edge]
        m[size] = round(m[size] + delta, 2)
        m[key] = round(m[key] + sign * delta / 2, 2)
    return f


def _scale_plan(axis: str, f: float) -> Mutation:
    def g(s: dict) -> None:
        key, size = ("x", "width") if axis == "x" else ("y", "depth")
        for m in s["masses"]:
            m[key], m[size] = round(m[key] * f, 2), round(m[size] * f, 2)
    return g


def _scale_storeys(key: str, f: float) -> Mutation:
    def g(s: dict) -> None:
        s[key] = round(s[key] * f, 2)
    return g


def footprint_candidates(spec: dict, step: float) -> list[tuple[str, dict]]:
    """Small changes to the massing's proportions, by a relative step (e.g. 0.08 = 8%):
    each edge of each footprint in or out, the whole plan wider/narrower or deeper/shallower, and
    the ground-floor and upper storey heights (by half the step).

    The planner's wings are often too shallow and its blocks too narrow or off-centre; left in, the
    roof search picks roofs that fill those gaps. Moving one edge at a time lets a wing grow towards
    the front without moving its back, which width/depth/position changes could not do in one step."""
    out = []
    for i, m in enumerate(spec["masses"]):
        for edge in ("left", "right", "front", "back"):
            size = m["width"] if edge in ("left", "right") else m["depth"]
            for sgn, word in ((1, "out"), (-1, "in")):
                d = round(sgn * step * size, 2)
                cand = _apply(spec, [_move_edge(i, edge, d)])
                if cand is not None:
                    out.append((f"mass {i} ({m['name']}) {edge} edge {word} {abs(d):.2f} m", cand))
    for axis, word in (("x", "width"), ("y", "depth")):
        for sgn in (1, -1):
            cand = _apply(spec, [_scale_plan(axis, 1 + sgn * step)])
            if cand is not None:
                out.append((f"whole plan {word} x {1 + sgn * step:.2f}", cand))
    for key in ("ground_floor_height", "floor_height"):
        for sgn in (1, -1):
            cand = _apply(spec, [_scale_storeys(key, 1 + sgn * step / 2)])
            if cand is not None:
                out.append((f"{key.replace('_', ' ')} x {1 + sgn * step / 2:.2f}", cand))
    return out


def roof_height_candidates(spec: dict, i: int, twins: tuple[int, ...] = ()) -> list[tuple[str, dict]]:
    m = spec["masses"][i]
    cur = m["roof"]
    if cur["type"] == "flat":
        return []
    out = []
    for f in (0.8, 0.9, 1.1, 1.25):  # fine refinement after the joint type x height search
        h = round(cur["height"] * f, 2)
        cand = _apply(spec, [_set_roof(k, {"height": h}) for k in (i, *twins)])
        if cand is not None:
            out.append((f"{_names(spec, i, twins)} roof height {cur['height']} -> {h}", cand))
    return out


def window_count_candidates(spec: dict, i: int) -> list[tuple[str, dict]]:
    """windows_per_floor +-1 and +-2. The planner often counts only the windows it can see, and a wing
    in front hides part of a facade; rendering the alternatives settles the real count."""
    m, d = spec["masses"][i], spec["details"][i]
    f = d["facade"]
    n, ww = f["windows_per_floor"], f["window_width"]
    if n == 0:
        return []
    u = d.get("units", 1)                    # with units, every unit keeps the same windows: step by whole units
    along = m["width"] if d.get("facade_side", "front") == "front" else m["depth"]
    out = []
    for k in (n - 2 * u, n - u, n + u, n + 2 * u):
        if k < 1:
            continue
        new_ww = round(min(ww, 0.85 * along / k - 0.02), 2)  # shrink windows only if they would not fit

        def mut(s, k=k, new_ww=new_ww):
            s["details"][i]["facade"]["windows_per_floor"] = k
            s["details"][i]["facade"]["window_width"] = max(new_ww, 0.4)
        cand = _apply(spec, [mut])
        if cand is not None:
            out.append((f"mass {i} ({m['name']}) windows per floor {n} -> {k}", cand))
    return out


def feature_toggles(spec: dict, i: int) -> list[tuple[str, Mutation]]:
    """On/off alternatives for one mass's details, as (label, mutation)."""
    m, d = spec["masses"][i], spec["details"][i]
    f = d["facade"]
    ground = m.get("on_top_of") is None
    has_child = any(o.get("on_top_of") == i for o in spec["masses"])
    name = f"mass {i} ({m['name']})"

    def facade_flag(key: str) -> tuple[str, Mutation]:
        new = not f[key]
        return f"{name} {key} {'on' if new else 'off'}", lambda s: s["details"][i]["facade"].__setitem__(key, new)

    def count(key: str, on_value: int) -> tuple[str, Mutation]:
        new = 0 if d[key] else on_value
        return f"{name} {key} {d[key]} -> {new}", lambda s: s["details"][i].__setitem__(key, new)

    out = [facade_flag("cornice")]
    if ground:
        out.append(facade_flag("storefront"))
    if m["num_floors"] >= 2:
        out.append(facade_flag("floor_bands"))
    if f["windows_per_floor"] > 0:
        out.append(facade_flag("pilasters"))
        if m["num_floors"] >= 2:
            new = not d["has_balconies"]
            out.append((f"{name} balconies {'on' if new else 'off'}",
                        lambda s, new=new: s["details"][i].__setitem__("has_balconies", new)))
    if m["roof"]["type"] != "flat":
        out.append(count("dormers", 3))
    out.append(count("chimneys", 1))
    if m["roof"]["type"] == "flat" and not has_child:
        out.append(count("rooftop_units", 2))
    if ground:
        out += type_toggles(spec, i)
    return out


def type_toggles(spec: dict, i: int) -> list[tuple[str, Mutation]]:
    """On/off alternatives for the building-type details. Offered only once the planner has named a
    building_type, so generic buildings (and the benchmark) are searched exactly as before."""
    btype = spec.get("building_type", "generic")
    m, d = spec["masses"][i], spec["details"][i]
    f = d["facade"]
    name = f"mass {i} ({m['name']})"
    out: list[tuple[str, Mutation]] = []

    def detail(key: str, on_value, off_value) -> None:
        on = not d.get(key)
        new = on_value if on else off_value
        out.append((f"{name} {key} {'on' if on else 'off'}", lambda s: s["details"][i].__setitem__(key, new)))

    def flag(key: str) -> None:
        new = not f.get(key, False)
        out.append((f"{name} {key} {'on' if new else 'off'}", lambda s: s["details"][i]["facade"].__setitem__(key, new)))

    if btype in ("house", "townhouse") and d.get("has_door"):
        detail("porch", {"depth": 2.2, "width_fraction": 0.5, "posts": 2}, None)
        detail("front_steps", 3 if btype == "townhouse" else 2, 0)
        if f["windows_per_floor"] and not f["storefront"]:
            detail("bay_windows", 1, 0)
    if btype == "house" and d.get("has_door") and not d.get("porch") and d.get("units", 1) == 1:
        detail("portico", {"columns": 4, "style": "round", "pediment": True, "storeys": 1, "depth": 2.6,
                           "width_fraction": 0.45}, None)
    if btype in ("house", "townhouse") and d.get("bay_windows"):
        cur = d.get("bay_shape") or "angled"
        for shape in ("angled", "box", "round"):
            if shape != cur:
                out.append((f"{name} bay_shape {cur} -> {shape}",
                            lambda s, shape=shape: s["details"][i].__setitem__("bay_shape", None if shape == "angled" else shape)))
    if btype == "house" and not d.get("has_door") and m["num_floors"] == 1:
        detail("garage_door", True, False)
    if btype == "townhouse":
        detail("party_walls", True, False)
    if btype == "mall" and not f.get("canopy") and not d.get("porch") and not d.get("portico"):
        detail("colonnade", "square", None)
    if btype == "mall":
        flag("canopy")
        if f["storefront"]:
            flag("sign_band")
        flag("curtain_wall")
    if btype in ("townhouse", "mall") and f["windows_per_floor"]:
        u, per = d.get("units", 1), f["windows_per_floor"] // max(1, d.get("units", 1))
        for k in (u - 1, u + 1):
            if k >= 1:
                def mut(s, k=k):
                    s["details"][i]["units"] = k
                    s["details"][i]["facade"]["windows_per_floor"] = per * k
                out.append((f"{name} units {u} -> {k}", mut))
    return out


def feature_candidates(spec: dict, i: int) -> list[tuple[str, dict, Mutation]]:
    out = []
    for label, mut in feature_toggles(spec, i):
        cand = _apply(spec, [mut])
        if cand is not None:
            out.append((label, cand, mut))
    return out


def combine(spec: dict, muts: list[Mutation]) -> dict | None:
    return _apply(spec, muts)


visible_roof_masses = _visible_roof_masses
