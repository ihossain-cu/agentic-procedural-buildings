"""Agent logic as plain async functions over a state dict.

graph.py wires these into a LangGraph StateGraph. Keeping them free of
LangGraph imports lets them be tested with a fake LLM and an in-process MCP server.

Hierarchical, coarse-to-fine:

  Stage 1 - massing   massing_planner -> renderer (details off) -> massing_critic (loop)
                      scored by silhouette IoU against the target
  Stage 2 - details   detail_planner  -> renderer (full)        -> detail_critic (loop)
                      massing frozen at the best stage-1 result; scored by IoU + SSIM
  Then                approval (human-in-the-loop) -> exporter

Render-and-test search (no LLM) settles discrete choices the vision agents guess badly:
  roof_search      after stage 1: first a mirrored copy of a lone off-centre wing (a U plan's second wing
                   is invisible in the front outline); before each sweep the wall and roof colours are
                   measured from the target (fit_palette); then, for each visible roof (a U plan's two
                   wings as one pair, with one roof), every roof type /
                   ridge direction at a ladder of heights, each also tried with chimneys and rooftop
                   units (the target shows them), scored by silhouette IoU minus a colour term (a wing's
                   roof inside the main body's outline changes colours, not the silhouette); two sweeps;
                   then the outlines of shaped masses (corner size, sides, court; version 12)
  feature_search   after the detail planner: window counts for every mass (two sweeps), scored by the
                   detected window rows including window POSITIONS; then each on/off detail (balconies, cornice, bands, pilasters,
                   storefront, dormers, chimneys, rooftop units) toggled per mass, scored by detail_error

Measurement tools (MCP), used so the agents do not have to judge by eye:
  count_windows        rows/columns of windows in the target (and each render): storeys, windows per floor
  diagnose_difference  overlay image + where the silhouettes differ, for every critic turn
Stopping guards: with a target image, a critic cannot end the massing stage while IoU is below
massing_accept_iou, nor the detail stage while the detected window layout differs from the target's.
Fallback: if an LLM call after the massing planner still gives no valid spec after max_repairs
repairs, the node keeps the last valid spec (the critic's stage ends there; the detail planner falls
back to the fixed massing with blank details, which feature_search can still improve) instead of
failing the run. The massing planner has no earlier spec, so it still raises SpecRepairError.
"""

from __future__ import annotations

import copy

import asyncio
from dataclasses import dataclass
from typing import Any, Callable

from ..spec import blank_details, validate_spec
from .llm import StructuredLLM, image_block
from .prompts import (
    DETAIL_CRITIC_SYSTEM,
    DETAIL_PLANNER_SYSTEM,
    MASSING_CRITIC_SYSTEM,
    MASSING_PLANNER_SYSTEM,
    DetailCritique,
    DetailPlan,
    MassingCritique,
    MassingPlan,
    history_summary,
    to_json,
)
from .search import (
    combine,
    cue_masses,
    cue_shapes,
    feature_candidates,
    flat_roofs,
    footprint_candidates,
    mirrored_wing_candidates,
    u_plan_candidates,
    wing_depth_candidates,
    wing_host,
    wing_twins,
    roof_attachment_candidates,
    roof_height_candidates,
    roof_key,
    roof_type_candidates,
    shape_candidates,
    strip_attachments,
    visible_roof_masses,
    window_count_candidates,
)
from .tools import McpTools


class SpecRepairError(RuntimeError):
    def __init__(self, message: str, repairs: int = 0):
        super().__init__(message)
        self.repairs = repairs  # repair attempts spent before giving up


@dataclass
class AgentSettings:
    max_massing_iterations: int = 4
    max_detail_iterations: int = 2   # evaluation: the detail critic adds little once the searches run
    massing_threshold: float = 0.93   # silhouette IoU that ends stage 1 automatically
    massing_accept_iou: float = 0.90  # below this a critic may not declare the massing a match
    score_threshold: float = 0.92     # combined score that ends stage 2 automatically
    require_window_match: bool = True # detail critic may not stop while window layouts differ
    roof_search: bool = True
    feature_search: bool = True
    feature_min_gain: float = 0.01   # relative detail_error reduction needed to accept a toggle
    window_sweeps: int = 2           # passes of the window-count search over all masses
    roof_sweeps: int = 2             # passes of the roof search over all visible roofs
    roof_attachments: bool = True    # score roof shapes with chimneys / rooftop units as well
    wing_search: bool = True         # before the roof search: try mirroring a lone off-centre wing
    wing_min_gain: float = 0.01      # score gain needed to add a mirrored wing
    u_plan_search: bool = True       # ...and rebuilding 2-3 side-by-side ground masses as a U plan
    u_plan_min_gain: float = 0.005   # score gain needed to rebuild as a U plan
    palette_fit: bool = True         # roof search: measure wall and roof colours from the target before each sweep
    wing_pairs: bool = True          # roof search: a U plan's mirrored wings get one roof, searched together
    wing_depth_search: bool = False  # roof search: a wing's hidden back edge searched jointly with its roof
                                     # (off: no gain offline, ~2x renders, and it moves correct wings)
    footprint_search: bool = False   # before the roof search: refine edges, plan scale and storey heights
                                     # (off: offline on the quick-run massing it fixed t002 but broke t001/t003, ~2.5x renders)
    footprint_steps: tuple = (0.16, 0.08, 0.04)   # relative step sizes, coarse to fine
    footprint_max_moves: int = 6     # accepted moves per step size
    footprint_min_gain: float = 0.002  # silhouette IoU gain needed to accept a move
    shape_search: bool = True        # after the roof search: refine shaped masses' outlines (corner size,
                                     # corners, sides, court; rectangles are never offered a shape)
    shape_kind_search: bool = False  # ...and also try the neighbouring kinds (chamfered <-> rounded, polygon
                                     # <-> circle, a plain rectangle); off: offline it replaced correct kinds
    shape_min_gain: float = 0.002    # silhouette IoU gain needed to change an outline
    wall_cues: bool = True           # measure wall directions on the three-quarter views (measure.wall_directions)
                                     # and give them to the massing planner and critic
    cue_shape_search: bool = True    # outline search: offer shapes to a RECTANGULAR mass where the target's
                                     # measured walls are not square to the front (only there)
    roof_colour_weight: float = 4.0  # roof search score = IoU - weight x detail_error (0 = IoU only)
    roof_score: str = "region"       # "region": score each roof where it can appear; "whole": the whole image
    max_repairs: int = 3
    fallback_to_last_valid: bool = True  # keep the last valid spec instead of failing the run
    resolution: int = 512


# ------------------------------------------------------------------- helpers
def _flatten(obj, prefix=""):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            out.update(_flatten(v, f"{prefix}{k}."))
        return out
    if isinstance(obj, list):
        out = {}
        for i, v in enumerate(obj):
            out.update(_flatten(v, f"{prefix}{i}."))
        return out
    return {prefix[:-1]: obj}


def diff_specs(old: dict | None, new: dict) -> str:
    if old is None:
        return ""
    a, b = _flatten(old), _flatten(new)
    changed = [f"{k}: {a.get(k)} -> {b.get(k)}" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    return ", ".join(changed) if changed else "nothing"


def _without_attachments(spec: dict, i: int) -> dict:
    d = spec["details"][i]
    if not (d["chimneys"] or d["rooftop_units"]):
        return spec
    out = {**spec, "details": list(spec["details"])}
    out["details"][i] = {**d, "chimneys": 0, "rooftop_units": 0}
    return out


def layout_of(spec: dict) -> dict:
    return {k: v for k, v in spec.items() if k != "details"}


def with_blank_details(building: dict) -> dict:
    return {**building, "details": [blank_details().model_dump(mode="json") for _ in building["masses"]]}


async def structured_with_repair(
    llm: StructuredLLM,
    messages: list[dict],
    schema,
    to_spec: Callable[[Any], dict],
    max_repairs: int,
) -> tuple[Any, dict, int]:
    """Call the LLM, build a full spec from its answer and validate it. On failure, send the
    errors back and retry. Returns (parsed_output, validated_spec_dict, number_of_repairs)."""
    msgs = list(messages)
    last_error = ""
    for attempt in range(max_repairs + 1):
        parsed, err = await asyncio.to_thread(llm, msgs, schema)
        if parsed is not None:
            spec, errors = validate_spec(to_spec(parsed))
            if spec is not None:
                return parsed, spec.model_dump(mode="json"), attempt
            err = "; ".join(errors)
            msgs = msgs + [{"role": "assistant", "content": parsed.model_dump_json()}]
        last_error = err or "unknown error"
        msgs = msgs + [{
            "role": "user",
            "content": f"That answer is invalid: {last_error}\nReturn a corrected answer that satisfies every rule.",
        }]
    raise SpecRepairError(f"no valid spec after {max_repairs} repairs: {last_error}", max_repairs)


async def critique_with_guard(
    llm, messages, schema, to_spec, max_repairs, unchanged: Callable[[Any, dict], bool], objection: str | None,
    fallback: bool = False,
):
    """Run a critic. If it wants to stop but an objective check says a difference remains,
    tell it so once and ask again. Returns (parsed, spec, repairs, overruled, fell_back).
    With fallback, a retry that gives no valid spec keeps the critic's first (valid) answer."""
    parsed, spec, repairs = await structured_with_repair(llm, messages, schema, to_spec, max_repairs)
    if objection and unchanged(parsed, spec):
        retry = messages + [
            {"role": "assistant", "content": parsed.model_dump_json()},
            {"role": "user", "content": f"{objection} Find the difference and return a changed answer."},
        ]
        try:
            parsed, spec, more = await structured_with_repair(llm, retry, schema, to_spec, max_repairs)
        except SpecRepairError as exc:
            if not fallback:
                raise
            return parsed, spec, repairs + exc.repairs, True, True
        return parsed, spec, repairs + more, True, False
    return parsed, spec, repairs, False, False


def _fallback_update(state: dict, exc: SpecRepairError, who: str, kept: str) -> dict:
    return {"repairs": state.get("repairs", 0) + exc.repairs, "fallbacks": state.get("fallbacks", 0) + 1,
            "notes": [f"{who}: {exc}; kept {kept}"]}


def _goal_blocks(state: dict) -> list[dict]:
    blocks: list[dict] = []
    if state.get("prompt"):
        blocks.append({"type": "text", "text": f"Request: {state['prompt']}"})
    for view, path in (state.get("target_images") or {}).items():
        blocks += [{"type": "text", "text": f"Target image, {view} view:"}, image_block(path)]
    tw = state.get("target_windows")
    if tw:
        blocks.append({"type": "text", "text": (
            "Automatic window detection on the target's front view (trust these counts over your own "
            "visual count; x and z are fractions of the building outline, z = 0 at the ground):\n"
            + tw["summary"])})
    to = state.get("target_outline")
    if to:
        blocks.append({"type": "text", "text": "Measured on the target's three-quarter view. " + to["summary"]})
    return blocks


def _render_blocks(record: dict, label: str) -> list[dict]:
    blocks = []
    for view, path in record["renders"].items():
        blocks += [{"type": "text", "text": f"{label}, {view} view:"}, image_block(path)]
    return blocks


def _diagnosis_blocks(record: dict) -> list[dict]:
    blocks = []
    for view, d in (record.get("diagnosis") or {}).items():
        blocks += [
            {"type": "text", "text": (
                f"Silhouette overlay, {view} view: RED = in the target but missing from your building, "
                f"BLUE = in your building but not in the target, GREY = both.")},
            image_block(d["overlay"]),
            {"type": "text", "text": f"Measured differences ({view}):\n- " + "\n- ".join(d["notes"])},
        ]
    if record.get("windows"):
        blocks.append({"type": "text", "text": "Window detection on your render's front view:\n"
                       + record["windows"]["summary"]})
    if record.get("outline"):
        blocks.append({"type": "text", "text": "Measured on your render's three-quarter view. "
                       + record["outline"]["summary"]})
    return blocks


def _kinds_by_name(spec: dict) -> dict[str, str]:
    return {m["name"]: (m.get("shape") or {}).get("kind", "rect") for m in spec["masses"]}


def _keep_measured_kinds(state: dict, old: dict, new: dict) -> tuple[dict, list[str]]:
    """Undo a critic's change of a ground mass's footprint kind (matched by name) that the measured wall
    directions do not support: a rectangle given a shape where no angled wall falls on it, or a shape
    made a rectangle where one does. In the version 13 LLM run the critic rounded a correct
    rectangular porch and hall. Without a three-quarter measurement nothing is changed."""
    to = state.get("target_outline")
    if not to:
        return new, []
    try:
        on = cue_masses(new, to.get("stretches") or [], rect_only=False)
    except Exception:
        return new, []
    before = {m["name"]: m for m in old["masses"]}
    out, kept = copy.deepcopy(new), []
    for i, m in enumerate(out["masses"]):
        prev = before.get(m["name"])
        if prev is None or m.get("on_top_of") is not None:
            continue
        k_old = (prev.get("shape") or {}).get("kind", "rect")
        k_new = (m.get("shape") or {}).get("kind", "rect")
        if k_old == k_new or "courtyard" in (k_old, k_new):
            continue
        measured = i in on
        if (k_old == "rect" and not measured) or (k_new == "rect" and measured):
            trial = copy.deepcopy(out)
            trial["masses"][i]["shape"] = copy.deepcopy(prev.get("shape"))
            trial["masses"][i]["roof"] = copy.deepcopy(prev["roof"])
            parsed, _ = validate_spec(trial)
            if parsed is not None:
                out = parsed.model_dump(mode="json")
                kept.append(f"mass {i} ({m['name']}) as {k_old}, not {k_new}")
    return out, kept


def _outline_nudge(state: dict, spec: dict) -> str | None:
    """A note for the massing critic when the target's measured walls are not square to the front where
    the current massing has a rectangle (search.cue_masses)."""
    to = state.get("target_outline")
    if not to or not to.get("stretches"):
        return None
    try:
        hits = cue_masses(spec, to["stretches"])
    except Exception:   # an invalid spec has no projection; the critic gets the plain measurement
        return None
    if not hits:
        return None
    names = ", ".join(f"mass {i} ({spec['masses'][i]['name']}): {', '.join(s['reading'] for s in st)}"
                      for i, st in sorted(hits.items()))
    return ("The target's base has walls that are not square to the front where your massing has a plain "
            f"rectangle: {names}. A rectangle cannot match them by resizing. Give that mass a shape "
            "(cut -> chamfered, or a polygon; facets -> polygon; curve -> circle or rounded), unless the "
            "angled walls belong to another mass you have not drawn yet.")


# --------------------------------------------------------------------- nodes
def make_nodes(llm: StructuredLLM, tools: McpTools, settings: AgentSettings,
               ask_human: Callable[[dict], Any] | None):

    async def massing_planner(state: dict) -> dict:
        update: dict = {}
        front = (state.get("target_images") or {}).get("front")
        if front:
            tw = await tools.call("count_windows", {"image_path": front})
            if tw.get("ok"):
                update["target_windows"] = {"summary": tw["summary"], "signature": tw["signature"]}
        tq = (state.get("target_images") or {}).get("three_quarter")
        if tq and settings.wall_cues:
            wd = await tools.call("wall_directions", {"image_path": tq})
            if wd.get("ok"):
                update["target_outline"] = {"summary": wd["summary"], "stretches": wd["stretches"]}
        s = {**state, **update}
        content = _goal_blocks(s) + [{"type": "text", "text": (
            "Propose the building's massing. Use the window rows to count storeys: each mass's storeys "
            "equal the number of window rows in its x-range (ignore rows flagged as dormers). Before you "
            "choose each mass's shape, fill outline_check: look at its corners in the three-quarter view "
            "and at the measured wall directions.")}]
        messages = [{"role": "system", "content": MASSING_PLANNER_SYSTEM}, {"role": "user", "content": content}]
        parsed, spec, repairs = await structured_with_repair(
            llm, messages, MassingPlan, lambda p: with_blank_details(p.building.model_dump(mode="json")),
            settings.max_repairs)
        return {**update, "stage": "massing", "spec": spec, "iteration": 0, "repairs": repairs,
                "notes": [f"massing planner: {parsed.rationale}"]
                + ([f"massing planner outline check: {' | '.join(parsed.outline_check)}"] if parsed.outline_check else [])}

    async def renderer(state: dict) -> dict:
        stage = state["stage"]
        targets = state.get("target_images") or {}
        views = list(targets) or ["front", "three_quarter"]
        out = await tools.call("render_building", {
            "spec": state["spec"], "views": views, "resolution": settings.resolution,
            "massing_only": stage == "massing",
        })
        if not out.get("ok"):
            raise RuntimeError(f"render_building failed: {out.get('errors')}")
        metrics, diagnosis = {}, {}
        for view, target in targets.items():
            m = await tools.call("diagnose_difference", {"render_path": out["renders"][view], "target_path": target})
            if not m.get("ok"):
                raise RuntimeError(f"diagnose_difference failed: {m.get('errors')}")
            metrics[view] = {k: m[k] for k in ("iou", "ssim", "score")}
            diagnosis[view] = {"overlay": m["overlay"], "notes": m["notes"]}
        outline = None
        if (stage == "massing" and settings.wall_cues and "three_quarter" in targets
                and "three_quarter" in out["renders"]):
            wd = await tools.call("wall_directions", {"image_path": out["renders"]["three_quarter"]})
            if wd.get("ok"):
                outline = {"summary": wd["summary"], "stretches": wd["stretches"]}
        windows = None
        if stage == "details" and targets and "front" in out["renders"]:
            w = await tools.call("count_windows", {"image_path": out["renders"]["front"]})
            if w.get("ok"):
                windows = {"summary": w["summary"], "signature": w["signature"]}
        key = "iou" if stage == "massing" else "score"
        score = sum(m[key] for m in metrics.values()) / len(metrics) if metrics else None
        prev = [h for h in state.get("history", []) if h["stage"] == stage]
        record = {
            "stage": stage, "iteration": state["iteration"], "spec": state["spec"],
            "renders": out["renders"], "metrics": metrics, "diagnosis": diagnosis, "windows": windows,
            "outline": outline, "score": score, "changed": diff_specs(prev[-1]["spec"] if prev else None, state["spec"]),
        }
        best_key = "best_massing" if stage == "massing" else "best"
        best = state.get(best_key)
        if best is None or score is None or (best.get("score") is not None and score > best["score"]):
            best = record  # with no target image, the latest accepted render is the best
        return {"history": [record], best_key: best}

    async def massing_critic(state: dict) -> dict:
        last, it = state["history"][-1], state["iteration"]
        stop = None
        if last["score"] is not None and last["score"] >= settings.massing_threshold:
            stop = f"silhouette IoU {last['score']:.3f} >= threshold"
        elif it + 1 >= settings.max_massing_iterations:
            stop = "max massing iterations reached"
        update: dict = {}
        if stop is None:
            content = (_goal_blocks(state) + _render_blocks(last, "Current massing render (details off)")
                       + _diagnosis_blocks(last))
            content.append({"type": "text", "text": (
                f"Current massing:\n{to_json(layout_of(last['spec']))}\n\n"
                f"Silhouette IoU per view: { {v: m['iou'] for v, m in last['metrics'].items()} or 'no target image'}\n"
                f"Previous massing iterations:\n{history_summary(state['history'], 'massing')}\n\n"
                "Compare the massing with the goal and return the revised building.")})
            nudge = _outline_nudge(state, last["spec"])
            if nudge:
                content.append({"type": "text", "text": nudge})
            prev = [h for h in state["history"] if h["stage"] == "massing"][:-1]
            if (prev and last["score"] is not None and prev[-1]["score"] is not None
                    and last["score"] - prev[-1]["score"] < 0.01 and last["score"] < settings.massing_accept_iou):
                content.append({"type": "text", "text": (
                    f"IoU changed by only {last['score'] - prev[-1]['score']:+.3f} since the previous iteration: "
                    "resizing is not closing the gap. Consider a STRUCTURAL change instead: add a mass (for example "
                    "a wing projecting towards the viewer where the window spacing changes, or a wing hidden behind "
                    "the main body's outline but visible in the three-quarter view), remove a mass, or change stacking.")})
            messages = [{"role": "system", "content": MASSING_CRITIC_SYSTEM}, {"role": "user", "content": content}]
            objection = None
            if last["score"] is not None and last["score"] < settings.massing_accept_iou:
                objection = (f"The silhouette IoU is only {last['score']:.3f} (below {settings.massing_accept_iou}), "
                             "so the massing does not match yet: the red and blue areas in the overlay show where.")
            try:
                parsed, spec, repairs, overruled, fell_back = await critique_with_guard(
                    llm, messages, MassingCritique, lambda p: with_blank_details(p.building.model_dump(mode="json")),
                    settings.max_repairs, lambda p, s: p.matches_goal or s == last["spec"], objection,
                    settings.fallback_to_last_valid)
            except SpecRepairError as exc:
                if not settings.fallback_to_last_valid:
                    raise
                update = _fallback_update(state, exc, f"massing critic {it}", "the best valid massing so far")
                stop = "no valid spec from the massing critic; kept the best valid massing"
            else:
                notes = [f"massing critic {it}: {parsed.assessment} Issues: {parsed.issues}"]
                if fell_back:
                    notes.append(f"massing critic {it}: no valid spec after being sent back; kept its first answer")
                update = {"repairs": state.get("repairs", 0) + repairs,
                          "overrules": state.get("overrules", 0) + overruled, "notes": notes}
                if fell_back:
                    update["fallbacks"] = state.get("fallbacks", 0) + 1
                spec, kept = _keep_measured_kinds(state, last["spec"], spec)
                if kept:
                    notes.append(f"massing critic {it}: kept the measured outline of " + "; ".join(kept))
                if parsed.matches_goal or spec == last["spec"]:
                    stop = "critic judged the massing a match"
                else:
                    return {**update, "spec": spec, "iteration": it + 1}
        # stage 1 done: freeze the best massing and hand over to the detail stage
        return {**update, "stage": "details", "massing_stop_reason": stop,
                "spec": state["best_massing"]["spec"], "iteration": 0}

    async def detail_planner(state: dict) -> dict:
        layout = layout_of(state["best_massing"]["spec"])
        content = _goal_blocks(state) + _render_blocks(state["best_massing"], "Fixed massing (details off)")
        content.append({"type": "text", "text": (
            f"Fixed massing ({len(layout['masses'])} masses, do not change):\n{to_json(layout)}\n\n"
            "Use the detected window rows for windows per floor: match each row segment's x-range to the "
            "mass in front at that position. Very wide windows on the ground row mean a storefront; "
            "rows flagged as dormers mean dormers on that mass's roof.\n"
            f"Return exactly {len(layout['masses'])} detail entries, one per mass in this order.")})
        messages = [{"role": "system", "content": DETAIL_PLANNER_SYSTEM}, {"role": "user", "content": content}]
        try:
            parsed, spec, repairs = await structured_with_repair(
                llm, messages, DetailPlan,
                lambda p: {**layout, "finish": p.finish.model_dump(mode="json") if p.finish else layout.get("finish"),
                           "details": [d.model_dump(mode="json") for d in p.details]}, settings.max_repairs)
        except SpecRepairError as exc:
            if not settings.fallback_to_last_valid:
                raise
            # the frozen massing with blank details was validated in stage 1; feature_search can still add details
            return {**_fallback_update(state, exc, "detail planner", "the fixed massing with blank details"),
                    "spec": state["best_massing"]["spec"], "iteration": 0}
        return {"spec": spec, "iteration": 0, "repairs": state.get("repairs", 0) + repairs,
                "notes": [f"detail planner: {parsed.rationale}"]}

    async def detail_critic(state: dict) -> dict:
        last, it = state["history"][-1], state["iteration"]
        tw, rw = state.get("target_windows"), last.get("windows")
        windows_differ = bool(settings.require_window_match and tw and rw and tw["signature"] != rw["signature"])
        if last["score"] is not None and last["score"] >= settings.score_threshold and not windows_differ:
            return {"done": True, "stop_reason": f"score {last['score']:.3f} >= threshold"}
        if it + 1 >= settings.max_detail_iterations:
            return {"done": True, "stop_reason": "max detail iterations reached"}
        layout = layout_of(last["spec"])
        content = _goal_blocks(state) + _render_blocks(last, "Current render") + _diagnosis_blocks(last)
        content.append({"type": "text", "text": (
            f"Fixed massing (do not change):\n{to_json(layout)}\n\n"
            f"Current details (one per mass):\n{to_json(last['spec']['details'])}\n\n"
            f"Image similarity to target (IoU / SSIM / score): {last['metrics'] or 'no target image'}\n"
            f"Previous detail iterations:\n{history_summary(state['history'], 'details')}\n\n"
            "Compare the window detection of the target and your render row by row first.\n"
            + (f"These on/off details were VERIFIED by rendering the alternatives against the target; do not "
               f"reverse them without clear evidence:\n{state['verified_features']}\n" if state.get("verified_features") else "")
            + 
            f"Return exactly {len(layout['masses'])} revised detail entries.")})
        messages = [{"role": "system", "content": DETAIL_CRITIC_SYSTEM}, {"role": "user", "content": content}]
        objection = None
        if windows_differ:
            objection = ("The detected window layouts of the target and your render differ "
                         f"(windows per row, bottom to top: target {tw['signature']}, render {rw['signature']}), "
                         "so the details do not match yet.")
        try:
            parsed, spec, repairs, overruled, fell_back = await critique_with_guard(
                llm, messages, DetailCritique,
                lambda p: {**layout, "details": [d.model_dump(mode="json") for d in p.details]}, settings.max_repairs,
                lambda p, s: p.matches_goal or s == last["spec"], objection, settings.fallback_to_last_valid)
        except SpecRepairError as exc:
            if not settings.fallback_to_last_valid:
                raise
            return {**_fallback_update(state, exc, f"detail critic {it}", "the best valid model so far"),
                    "done": True, "stop_reason": "no valid spec from the detail critic; kept the best valid model"}
        update = {"repairs": state.get("repairs", 0) + repairs, "overrules": state.get("overrules", 0) + overruled,
                  "notes": [f"detail critic {it}: {parsed.assessment} Issues: {parsed.issues}"]}
        if fell_back:
            update["fallbacks"] = state.get("fallbacks", 0) + 1
            update["notes"].append(f"detail critic {it}: no valid spec after being sent back; kept its first answer")
        if parsed.matches_goal or spec == last["spec"]:
            return {**update, "done": True, "stop_reason": "critic judged the details a match"}
        return {**update, "spec": spec, "iteration": it + 1}

    async def _score_all(specs: list[dict], targets: dict, **kw) -> list[dict]:
        """score_variants in chunks of at most 40 specs."""
        results = []
        for k in range(0, len(specs), 40):
            out = await tools.call("score_variants", {"specs": specs[k:k + 40], "target_images": targets, **kw})
            if not out.get("ok"):
                raise RuntimeError(f"score_variants failed: {out.get('errors')}")
            results += out["results"]
        return results

    async def roof_search(state: dict) -> dict:
        targets = state.get("target_images") or {}
        best = state["best_massing"]
        if not settings.roof_search or not targets or best.get("score") is None:
            return {}
        # Score = silhouette IoU - roof_colour_weight x detail_error. IoU alone cannot see a roof that
        # lies inside another mass's outline (a wing's roof in front of a taller main body); the colour
        # term sees roof-coloured against wall-coloured pixels there. Both are averaged over the views.
        # With roof_score="region" both terms are measured only where mass i's roof can appear
        # (camera.roof_region_mask), so footprint and wall errors elsewhere do not pick the roof.
        region = settings.roof_score == "region"

        def rs(r: dict) -> float:
            if region and "roof_iou" in r:
                return r["roof_iou"] - settings.roof_colour_weight * r["roof_detail_error"]
            return r["iou"] - settings.roof_colour_weight * r["detail_error"]

        def kw(i: int, twins: tuple = (), host: int | None = None) -> dict:
            if not region:
                return {}
            idx = [i, *twins] + ([host] if host is not None else [])
            return {"roof_region_mass": idx if len(idx) > 1 else i}

        # The massing spec has blank details, so rendering it with massing_only=False only adds the
        # chimneys and rooftop units the search puts on while scoring; they are removed at the end.
        start = best["spec"]
        work, notes, tried, changes = start, [], 0, 0
        # 0) a U plan's second wing, which the front outline does not show
        if settings.wing_search and "three_quarter" in targets:   # the front view cannot show it
            # each candidate with the score gain it needs: a mirrored wing, or the whole plan rebuilt as a U
            wc = [(label, c, settings.wing_min_gain) for label, c in mirrored_wing_candidates(work)]
            if settings.u_plan_search:
                wc += [(label, c, settings.u_plan_min_gain) for label, c in u_plan_candidates(work)]
            if wc:
                res = await _score_all([work] + [c for _, c, _ in wc], targets)
                tried += len(wc) + 1
                if res[0].get("ok"):
                    here = rs(res[0])
                    scored = [(rs(r) - gain, rs(r), label, c) for (label, c, gain), r in zip(wc, res[1:]) if r.get("ok")]
                    if scored:
                        margin, sc, label, c = max(scored, key=lambda t: t[0])
                        if margin > here:
                            notes.append(f"wing search: {label} (roof score {here:.3f} -> {sc:.3f})")
                            work, changes = c, changes + 1
        # 0b) footprint and storey proportions, scored on silhouettes with every roof flat, so that no
        # roof can stand in for a missing wall. If anything moves, the roof search starts from flat roofs.
        if settings.footprint_search:
            flat = flat_roofs(work)
            r0 = (await _score_all([flat], targets, massing_only=True))[0]
            tried += 1
            if r0.get("ok"):
                cur, moved = r0["iou"], False
                for step in settings.footprint_steps:
                    for _ in range(settings.footprint_max_moves):
                        fc = footprint_candidates(flat, step)
                        if not fc:
                            break
                        res = await _score_all([c for _, c in fc], targets, massing_only=True)
                        tried += len(fc)
                        scored = [(r["iou"], label, c) for (label, c), r in zip(fc, res) if r.get("ok")]
                        if not scored:
                            break
                        sc, label, c = max(scored, key=lambda t: t[0])
                        if sc <= cur + settings.footprint_min_gain:
                            break
                        notes.append(f"footprint search: {label} (silhouette IoU {cur:.3f} -> {sc:.3f})")
                        flat, cur, moved, changes = c, sc, True, changes + 1
                if moved:
                    work = flat
        for _sweep in range(settings.roof_sweeps):
            # The colour term compares roof-coloured with wall-coloured pixels, so a palette guessed a
            # little off can pick the wrong roof (a mansard scored below a gable on t001). Measure the
            # colours where each material shows; before the first sweep only the walls show (flat-roof
            # tops are wall-coloured), after it the roofs do too.
            if settings.palette_fit:
                fit = await tools.call("fit_palette", {"spec": work, "target_images": targets,
                                                       "resolution": settings.resolution})
                tried += 9
                if fit.get("ok") and fit.get("changed"):
                    old_pal = work["palette"]
                    work = {**work, "palette": fit["palette"]}
                    moved = ", ".join(f"{k} {old_pal[k]} -> {v}" for k, v in fit["palette"].items() if old_pal[k] != v)
                    notes.append(f"palette fit: {moved} (detail error {fit['detail_error_before']:.3f} -> "
                                 f"{fit['detail_error_after']:.3f})")
                    changes += 1
            changed, done = False, set()
            for i in visible_roof_masses(work):
                if i in done:
                    continue
                twins = wing_twins(work, i) if settings.wing_pairs else ()
                done.update(twins)
                # A wing's back edge is hidden inside the body it joins, so it is searched together with
                # the roof, scored inside the union of the wing's and the host's roof regions (the same
                # pixels for every depth, so the depths can be compared).
                host = wing_host(work, i) if settings.wing_depth_search else None
                k_i = kw(i, twins, host)
                # 1) every shape at a ladder of heights, without attachments (and at each wing depth)
                bare = _without_attachments(work, i)
                variants = [("", bare)] + ([(f" ({lab})", v) for lab, v in wing_depth_candidates(bare, i, twins)]
                                           if host is not None else [])
                cands = []
                for vlab, v in variants:
                    cands += [("current roof" + vlab, v)] + [(lab + vlab, c) for lab, c in roof_type_candidates(v, i, twins)]
                res = await _score_all([c for _, c in cands], targets, **k_i)
                tried += len(cands)
                shapes: dict[str, tuple[float, str, dict]] = {}   # roof shape -> best (iou, label, spec)
                cur_d = work["masses"][i]["depth"]
                for (label, cand), r in zip(cands, res):
                    k = roof_key(cand["masses"][i]["roof"])
                    if k == roof_key(work["masses"][i]["roof"]) and abs(cand["masses"][i]["depth"] - cur_d) > 0.01:
                        k += " (other wing depth)"   # the same roof on a moved wing is a change, not a keep
                    if r.get("ok") and (k not in shapes or rs(r) > shapes[k][0]):
                        shapes[k] = (rs(r), label, cand)
                # 2) each shape at its best height again, with chimneys / rooftop units
                if settings.roof_attachments:
                    att = [(k, lab, c) for k, (_, _, base) in shapes.items()
                           for lab, c in roof_attachment_candidates(base, i)]
                    res = await _score_all([c for _, _, c in att], targets, **k_i)
                    tried += len(att)
                    for (k, lab, c), r in zip(att, res):
                        if r.get("ok") and rs(r) > shapes[k][0]:
                            shapes[k] = (rs(r), f"{shapes[k][1]} ({lab})", c)
                cur_k = roof_key(work["masses"][i]["roof"])
                if cur_k not in shapes:
                    continue
                win = max(shapes, key=lambda k: shapes[k][0])
                if win != cur_k and shapes[win][0] > shapes[cur_k][0] + 0.002:
                    notes.append(f"roof search: {shapes[win][1].replace('current roof', 'mass ' + str(i))} "
                                 f"(roof score {shapes[cur_k][0]:.3f} -> {shapes[win][0]:.3f})")
                    work, cur, changed, changes = shapes[win][2], shapes[win][0], True, changes + 1
                else:
                    work, cur = shapes[cur_k][2], shapes[cur_k][0]   # same roof, best attachments
                # 3) fine height refinement of the chosen roof (hill-climb between the ladder's rungs)
                for _ in range(3):
                    hc = roof_height_candidates(work, i, twins)
                    if not hc:
                        break
                    res = await _score_all([c for _, c in hc], targets, **k_i)
                    tried += len(hc)
                    scored = [(rs(r), label, c) for (label, c), r in zip(hc, res) if r.get("ok")]
                    if not scored:
                        break
                    iou, label, c = max(scored, key=lambda t: t[0])
                    if iou <= cur + 0.002:
                        break
                    notes.append(f"roof search: {label} (roof score {cur:.3f} -> {iou:.3f})")
                    work, cur, changed, changes = c, iou, True, changes + 1
            if not changed:
                break
        # 4) the outlines of shaped masses (version 12): the planner names the kind (chamfered, polygon,
        # courtyard...) but cannot measure its corner size, number of sides or court. Scored on massing
        # silhouettes WITH the roofs just found: with flat roofs the outline was bent to imitate the roof
        # (a circle under a dome became a pentagon). Masses without a shape are skipped, so other
        # buildings are searched as before.
        # Version 13: a mass the planner left as a rectangle is offered shapes only where the target's
        # measured walls are not square to the front (search.cue_masses / cue_shapes), so buildings whose
        # base is all square are searched exactly as before.
        # The measured angles also give the side counts a polygon can have, so only those are tried, and
        # where they contradict the planner's kind (a circle with straight walls, a polygon that curves)
        # the neighbouring kinds are tried too, as shape_kind_search does for every mass.
        hinted: dict[int, list[dict]] = {}
        sides: dict[int, list[int]] = {}
        conflicted: set[int] = set()
        if settings.shape_search and settings.cue_shape_search and "three_quarter" in targets:
            to = state.get("target_outline")
            if to is None:
                wd = await tools.call("wall_directions", {"image_path": targets["three_quarter"]})
                to = {"stretches": wd.get("stretches") or []} if wd.get("ok") else {"stretches": []}
            if to["stretches"]:
                hinted = cue_masses(work, to["stretches"])
                for i, sts in cue_masses(work, to["stretches"], rect_only=False).items():
                    fit = sorted({n for st in sts for n in st.get("sides") or []})
                    if fit:
                        sides[i] = fit
                    # the planner's kind contradicts the measured walls (straight vs curved):
                    # let the outline search try the neighbouring kind for this mass
                    kind = (work["masses"][i].get("shape") or {}).get("kind", "rect")
                    readings = {st["reading"] for st in sts}
                    if (kind in ("circle", "rounded") and "curve" not in readings
                            or kind in ("chamfered", "polygon") and readings == {"curve"}):
                        conflicted.add(i)
        if settings.shape_search and (hinted or any((m.get("shape") or {}).get("kind", "rect") != "rect"
                                                    for m in work["masses"])):
            bare = strip_attachments(work)
            r0 = (await _score_all([bare], targets, massing_only=True))[0]
            tried += 1
            if r0.get("ok"):
                cur = r0["iou"]
                for i in range(len(bare["masses"])):
                    for _ in range(4 if i in hinted else 3):
                        sc_ = (shape_candidates(bare, i, kinds=settings.shape_kind_search or i in conflicted,
                                                sides=sides.get(i))
                               or cue_shapes(bare, i, hinted.get(i, [])))
                        if not sc_:
                            break
                        res = await _score_all([c for _, c in sc_], targets, massing_only=True)
                        tried += len(sc_)
                        scored = [(r["iou"], label, c) for (label, c), r in zip(sc_, res) if r.get("ok")]
                        if not scored:
                            break
                        sc, label, c = max(scored, key=lambda t: t[0])
                        if sc <= cur + settings.shape_min_gain:
                            break
                        notes.append(f"shape search: {label} (silhouette IoU {cur:.3f} -> {sc:.3f})")
                        bare, cur, changes = c, sc, changes + 1
                work = {**work, "masses": bare["masses"]}
                # A mass that was a rectangle during the roof sweeps could not be offered a dome or a
                # spire there (rectangles get the old candidates), so its roof type is searched again.
                for i in [i for i in hinted if (bare["masses"][i].get("shape") or {}).get("kind", "rect") != "rect"]:
                    b_i = _without_attachments(work, i)
                    m_i = b_i["masses"][i]
                    low = min(0.8 * min(m_i["width"], m_i["depth"]), 10.0)
                    # a spire lower than its base is wide looks like a hip: offline it replaced true hips
                    cands = [("current roof", b_i)] + [
                        (label, c) for label, c in roof_type_candidates(b_i, i)
                        if c["masses"][i]["roof"]["type"] != "spire" or c["masses"][i]["roof"]["height"] >= low - 0.01]
                    res = await _score_all([c for _, c in cands], targets, **kw(i))
                    tried += len(cands)
                    scored = [(rs(r), label, c) for (label, c), r in zip(cands, res) if r.get("ok")]
                    if not scored or scored[0][1] != "current roof":
                        continue
                    sc, label, c = max(scored, key=lambda t: t[0])
                    if label != "current roof" and sc > scored[0][0] + 0.002:
                        notes.append(f"roof search: {label} after its new outline "
                                     f"(roof score {scored[0][0]:.3f} -> {sc:.3f})")
                        work, changes = c, changes + 1
        update = {"search_renders": state.get("search_renders", 0) + tried,
                  "search_changes": state.get("search_changes", 0) + changes,
                  "notes": notes or [f"roof search: tried {tried} alternatives, kept the critic's roofs"]}
        found = [f"mass {i}: {d['chimneys']} chimneys, {d['rooftop_units']} rooftop units"
                 for i, d in enumerate(work["details"]) if d["chimneys"] or d["rooftop_units"]]
        if found:
            update["notes"].append("roof search: the outline matches best with " + "; ".join(found))
        spec = strip_attachments(work)
        if layout_of(spec) != layout_of(start):
            r = (await _score_all([spec], targets, massing_only=True))[0]
            tried += 1
            update["search_renders"] += 1
            record = {"stage": "massing", "iteration": best["iteration"] + 1, "spec": spec,
                      "renders": r["renders"], "metrics": {}, "diagnosis": {}, "windows": None,
                      "score": r["iou"], "changed": diff_specs(start, spec), "source": "roof search"}
            update.update({"history": [record], "best_massing": record, "spec": spec})
        return update

    async def feature_search(state: dict) -> dict:
        targets = state.get("target_images") or {}
        if not settings.feature_search or not targets:
            return {}
        spec = state["spec"]
        base = await tools.call("score_variants", {"specs": [spec], "target_images": targets})
        if not base.get("ok") or not base["results"][0].get("ok"):
            raise RuntimeError(f"score_variants failed: {base.get('errors') or base['results'][0].get('errors')}")
        cur, tried, notes, accepted_all = base["results"][0]["detail_error"], 1, [], []
        # 1) window counts, scored by the window detector (pixel difference is not reliable for counts
        #    far from the truth). Every mass first, then a second sweep: wings and the main body share
        #    window rows, so a wrong wing count can hide a wrong main count until the wing is fixed.
        #    Hill-climb so 3 -> 5 -> 6 is reachable.
        for _sweep in range(settings.window_sweeps):
            changed = False
            for i in range(len(spec["masses"])):
                for _ in range(3):
                    wc = window_count_candidates(spec, i)
                    if not wc:
                        break
                    out = await tools.call("score_variants", {"specs": [spec] + [c for _, c in wc],
                                                              "target_images": targets, "count_windows": True})
                    if not out.get("ok"):
                        raise RuntimeError(f"score_variants failed: {out.get('errors')}")
                    tried += len(wc) + 1
                    res = out["results"]
                    if not res[0].get("ok") or "window_distance" not in res[0]:
                        break
                    here = (res[0]["window_distance"], res[0]["detail_error"])
                    scored = [((r["window_distance"], r["detail_error"]), label, cand)
                              for (label, cand), r in zip(wc, res[1:]) if r.get("ok")]
                    if not scored:
                        break
                    key, label, cand = min(scored, key=lambda t: t[0])
                    if key[0] < here[0] - 1e-6 or (abs(key[0] - here[0]) <= 1e-6
                                                   and key[1] < here[1] * (1 - settings.feature_min_gain)):
                        notes.append(f"window search: {label} (window rows off by {here[0]:g} -> {key[0]:g})")
                        spec, cur, changed = cand, key[1], True
                        accepted_all.append(label)
                    else:
                        break
            if not changed:
                break
        for i in range(len(spec["masses"])):
            # 2) on/off features for this mass
            cands = feature_candidates(spec, i)
            if not cands:
                continue
            out = await tools.call("score_variants", {"specs": [c for _, c, _ in cands], "target_images": targets})
            if not out.get("ok"):
                raise RuntimeError(f"score_variants failed: {out.get('errors')}")
            tried += len(cands)
            good = [(r["detail_error"], label, cand, mut) for (label, cand, mut), r in zip(cands, out["results"])
                    if r.get("ok") and r["detail_error"] < cur * (1 - settings.feature_min_gain)]
            if not good:
                continue
            good.sort(key=lambda t: t[0])
            choice_err, choice_spec, choice_labels = good[0][0], good[0][2], [good[0][1]]
            if len(good) > 1:  # try all improving toggles together
                both = combine(spec, [g[3] for g in good])
                if both is not None:
                    r = await tools.call("score_variants", {"specs": [both], "target_images": targets})
                    tried += 1
                    res = r["results"][0] if r.get("ok") else {}
                    if res.get("ok") and res["detail_error"] < choice_err:
                        choice_err, choice_spec, choice_labels = res["detail_error"], both, [g[1] for g in good]
            notes.append(f"feature search: {', '.join(choice_labels)} (detail error {cur:.4f} -> {choice_err:.4f})")
            spec, cur = choice_spec, choice_err
            accepted_all += choice_labels
        verified = []
        for i, (m, d) in enumerate(zip(spec["masses"], spec["details"])):
            f = d["facade"]
            on = [k for k in ("storefront", "cornice", "floor_bands", "pilasters") if f[k]]
            on += ["balconies"] if d["has_balconies"] else []
            on += [f"{k}={d[k]}" for k in ("dormers", "chimneys", "rooftop_units") if d[k]]
            on += [k for k in ("sign_band", "canopy", "curtain_wall") if f.get(k)]
            on += [k for k in ("porch", "garage_door", "party_walls") if d.get(k)]
            on += [f"{k}={d[k]}" for k in ("front_steps", "bay_windows") if d.get(k)]
            on += [f"units={d['units']}"] if d.get("units", 1) > 1 else []
            on += [f"facade faces {d['facade_side']}"] if d.get("facade_side", "front") != "front" else []
            verified.append(f"mass {i} ({m['name']}): {', '.join(on) or 'no optional features'}")
        return {"spec": spec, "search_renders": state.get("search_renders", 0) + tried,
                "search_changes": state.get("search_changes", 0) + len(accepted_all),
                "verified_features": "\n".join(verified),
                "notes": notes or [f"feature search: tried {tried} alternatives, kept the planner's details"]}

    async def approval(state: dict) -> dict:
        if ask_human is None:
            return {"approved": False}
        best = state["best"]
        answer = ask_human({
            "question": f"Export the best model (detail iteration {best['iteration']}) to a .blend file?",
            "score": best["score"], "renders": best["renders"],
        })
        return {"approved": bool(answer)}

    async def exporter(state: dict) -> dict:
        out = await tools.call("export_blend", {"spec": state["best"]["spec"], "name": state["export_name"]})
        return {"export_result": out}

    return {
        "massing_planner": massing_planner, "renderer": renderer, "massing_critic": massing_critic,
        "detail_planner": detail_planner, "detail_critic": detail_critic,
        "roof_search": roof_search, "feature_search": feature_search,
        "approval": approval, "exporter": exporter,
    }


def route_after_render(state: dict) -> str:
    return "massing_critic" if state["stage"] == "massing" else "detail_critic"


def route_after_massing_critic(state: dict) -> str:
    return "roof_search" if state["stage"] == "details" else "renderer"


def route_after_detail_critic(state: dict) -> str:
    return "approval" if state.get("done") else "renderer"
