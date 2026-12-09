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
        s["masses"][i]["roof"] = {**s["masses"][i]["roof"], **roof}
    return f


def roof_type_candidates(spec: dict, i: int) -> list[tuple[str, dict]]:
    """Every roof type x ridge direction x three heights, searched jointly.

    Type and height must be searched together: a mansard tried at a wrong (low) height loses to a
    low hip roof, and the height refinement afterwards would then only ever adjust the hip."""
    m = spec["masses"][i]
    w, d, cur = m["width"], m["depth"], m["roof"]
    ref = max(cur["height"] if cur["type"] != "flat" else 0.0, 0.3 * min(w, d), 1.5)
    heights = sorted({round(min(ref * f, 10.0), 2) for f in (0.6, 1.0, 1.5)})
    mansard_max = round(0.6 * min(w, d) - 0.05, 2)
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
    out = []
    for label, roof in options:
        same = (roof["type"] == cur["type"] and abs(roof.get("height", 0.0) - cur["height"]) < 0.05
                and (roof["type"] != "gable" or roof["ridge_axis"] == cur["ridge_axis"]))
        if same:
            continue
        cand = _apply(spec, [_set_roof(i, roof)])
        if cand is not None:
            out.append((f"mass {i} ({m['name']}) roof -> {label}", cand))
    return out


def roof_height_candidates(spec: dict, i: int) -> list[tuple[str, dict]]:
    m = spec["masses"][i]
    cur = m["roof"]
    if cur["type"] == "flat":
        return []
    out = []
    for f in (0.8, 1.25):  # fine refinement after the joint type x height search
        h = round(cur["height"] * f, 2)
        cand = _apply(spec, [_set_roof(i, {"height": h})])
        if cand is not None:
            out.append((f"mass {i} ({m['name']}) roof height {cur['height']} -> {h}", cand))
    return out


def window_count_candidates(spec: dict, i: int) -> list[tuple[str, dict]]:
    """windows_per_floor +-1 and +-2. The planner often counts only the windows it can see, and a wing
    in front hides part of a facade; rendering the alternatives settles the real count."""
    m, f = spec["masses"][i], spec["details"][i]["facade"]
    n, ww = f["windows_per_floor"], f["window_width"]
    if n == 0:
        return []
    out = []
    for k in (n - 2, n - 1, n + 1, n + 2):
        if k < 1:
            continue
        new_ww = round(min(ww, 0.85 * m["width"] / k - 0.02), 2)  # shrink windows only if they would not fit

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
