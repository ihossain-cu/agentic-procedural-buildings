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
  roof_search      after stage 1: every roof type / ridge direction / height for each visible roof,
                   scored by silhouette IoU; the best is kept
  feature_search   after the detail planner: each on/off detail (balconies, cornice, bands, pilasters,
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
    feature_candidates,
    roof_height_candidates,
    roof_type_candidates,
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
    return blocks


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
        s = {**state, **update}
        content = _goal_blocks(s) + [{"type": "text", "text": (
            "Propose the building's massing. Use the window rows to count storeys: each mass's storeys "
            "equal the number of window rows in its x-range (ignore rows flagged as dormers).")}]
        messages = [{"role": "system", "content": MASSING_PLANNER_SYSTEM}, {"role": "user", "content": content}]
        parsed, spec, repairs = await structured_with_repair(
            llm, messages, MassingPlan, lambda p: with_blank_details(p.building.model_dump(mode="json")),
            settings.max_repairs)
        return {**update, "stage": "massing", "spec": spec, "iteration": 0, "repairs": repairs,
                "notes": [f"massing planner: {parsed.rationale}"]}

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
            "score": score, "changed": diff_specs(prev[-1]["spec"] if prev else None, state["spec"]),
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
                lambda p: {**layout, "details": [d.model_dump(mode="json") for d in p.details]}, settings.max_repairs)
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

    async def roof_search(state: dict) -> dict:
        targets = state.get("target_images") or {}
        best = state["best_massing"]
        if not settings.roof_search or not targets or best.get("score") is None:
            return {}
        spec, cur, renders = best["spec"], best["score"], best["renders"]
        notes, tried, changes = [], 0, 0
        for i in visible_roof_masses(spec):
            for gen in (roof_type_candidates, roof_height_candidates):
                cands = gen(spec, i)
                if not cands:
                    continue
                out = await tools.call("score_variants", {"specs": [c for _, c in cands],
                                                          "target_images": targets, "massing_only": True})
                if not out.get("ok"):
                    raise RuntimeError(f"score_variants failed: {out.get('errors')}")
                tried += len(cands)
                scored = [(r["iou"], label, cand, r) for (label, cand), r in zip(cands, out["results"]) if r.get("ok")]
                if scored:
                    iou, label, cand, r = max(scored, key=lambda t: t[0])
                    if iou > cur + 0.002:
                        notes.append(f"roof search: {label} (IoU {cur:.3f} -> {iou:.3f})")
                        spec, cur, renders, changes = cand, iou, r["renders"], changes + 1
        update = {"search_renders": state.get("search_renders", 0) + tried,
                  "search_changes": state.get("search_changes", 0) + changes,
                  "notes": notes or [f"roof search: tried {tried} alternatives, kept the critic's roofs"]}
        if changes:
            record = {"stage": "massing", "iteration": best["iteration"] + 1, "spec": spec, "renders": renders,
                      "metrics": {}, "diagnosis": {}, "windows": None, "score": cur,
                      "changed": diff_specs(best["spec"], spec), "source": "roof search"}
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
        for i in range(len(spec["masses"])):
            # 1) window count for this mass, scored by the window detector (pixel difference is not
            #    reliable for counts far from the truth); hill-climb so 3 -> 5 -> 6 is reachable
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
                if key[0] < here[0] or (key[0] == here[0] and key[1] < here[1] * (1 - settings.feature_min_gain)):
                    notes.append(f"window search: {label} (window rows off by {here[0]} -> {key[0]})")
                    spec, cur = cand, key[1]
                    accepted_all.append(label)
                else:
                    break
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
