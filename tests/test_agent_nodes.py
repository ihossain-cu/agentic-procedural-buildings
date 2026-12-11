"""Agent logic tests. The driver below follows the same edges and routing
functions as graph.py, so the two-stage loop is tested without LangGraph."""

import anyio
import pytest

from pba.agent.nodes import (
    AgentSettings,
    make_nodes,
    route_after_detail_critic,
    route_after_massing_critic,
    route_after_render,
)
from pba.agent.prompts import DetailCritique, DetailPlan, MassingCritique, MassingPlan
from pba.agent.tools import McpTools
from pba.mcp_server import create_server
from pba.spec import BuildingSpec, MassDetails, MassingFields, RoofType, blank_details

from .conftest import ScriptedLLM

DET = blank_details().model_dump(mode="json")
NO_SEARCH = {"roof_search": False, "feature_search": False}  # for tests of the critic loop itself
WIN = dict(DET["facade"], windows_per_floor=6, window_width=1.2)
TRUTH = BuildingSpec.model_validate({
    "masses": [
        {"name": "podium", "width": 30, "depth": 20, "num_floors": 2, "roof": {"type": "flat"}},
        {"name": "tower", "width": 12, "depth": 10, "num_floors": 8, "on_top_of": 0},
    ],
    "details": [dict(DET, has_door=True, facade=dict(WIN, windows_per_floor=8)), dict(DET, facade=WIN)],
})
LAYOUT = {k: v for k, v in TRUTH.model_dump(mode="json").items() if k != "details"}


def layout(**tower) -> MassingFields:
    data = {**LAYOUT, "masses": [LAYOUT["masses"][0], {**LAYOUT["masses"][1], **tower}]}
    return MassingFields.model_validate(data)


def details(tower_windows=6) -> list[MassDetails]:
    d = TRUTH.model_dump(mode="json")["details"]
    d[1]["facade"]["windows_per_floor"] = tower_windows
    return [MassDetails.model_validate(x) for x in d]


async def drive(nodes, state):
    def merge(update):
        for k, v in update.items():
            state[k] = state.get(k, []) + v if k in ("history", "notes") else v

    merge(await nodes["massing_planner"](state))
    node = "renderer"
    for _ in range(100):  # same safety net as LangGraph's recursion limit
        merge(await nodes[node](state))
        if node == "renderer":
            node = route_after_render(state)
        elif node == "massing_critic":
            node = route_after_massing_critic(state)
        elif node == "roof_search":
            node = "detail_planner"
        elif node == "detail_planner":
            node = "feature_search"
        elif node == "feature_search":
            node = "renderer"
        elif node == "detail_critic":
            node = route_after_detail_critic(state)
            if node == "approval":
                break
    else:
        raise RuntimeError("driver did not reach approval")
    merge(await nodes["approval"](state))
    if state.get("approved"):
        merge(await nodes["exporter"](state))
    return state


def run_agent(runner, llm, settings, ask, state):
    async def main():
        async with McpTools.in_process(create_server(runner)) as tools:
            return await drive(make_nodes(llm, tools, settings, ask), state)
    try:
        return anyio.run(main)
    except BaseExceptionGroup as group:  # unwrap errors raised inside the MCP client's task group
        exc = group
        while isinstance(exc, BaseExceptionGroup):
            exc = exc.exceptions[0]
        raise exc


@pytest.fixture
def target(runner):
    return {"front": runner.render(TRUTH, views=["front"], resolution=512).renders["front"]}


def test_two_stage_loop_repairs_converges_and_exports(runner, target):
    on_gable = layout().model_copy(deep=True)
    on_gable.masses[0].roof.type = RoofType.gable  # a tower cannot stand on a gable roof
    on_gable.masses[0].roof.height = 3.0
    llm = ScriptedLLM([
        MassingPlan(rationale="first try", building=on_gable),           # invalid -> repair
        MassingPlan(rationale="fixed", building=layout(num_floors=5)),     # valid but tower too short
        MassingCritique(assessment="tower too short", issues=["5 storeys, target 8"],
                        matches_goal=False, building=layout()),            # fixes massing
        # massing IoU now 1.0 -> stage 1 ends without another LLM call
        DetailPlan(rationale="guess", details=details(tower_windows=3)),   # wrong window count
        DetailCritique(assessment="too few windows", issues=["tower has 6 per floor"],
                       matches_goal=False, details=details(tower_windows=6)),
        # score now 1.0 -> stage 2 ends
    ])
    asked = []
    state = run_agent(runner, llm, AgentSettings(score_threshold=0.99, max_detail_iterations=4, **NO_SEARCH),
                      lambda p: asked.append(p) or True, {"target_images": target, "export_name": "t1"})

    assert not llm.outputs, "every scripted answer should be used"
    assert state["repairs"] == 1
    assert "must have a flat roof" in llm.calls[1][0][-1]["content"]
    stages = [(h["stage"], h["iteration"]) for h in state["history"]]
    assert stages == [("massing", 0), ("massing", 1), ("details", 0), ("details", 1)]
    massing, detail = state["history"][:2], state["history"][2:]
    assert massing[0]["score"] < 1.0 and massing[1]["score"] == pytest.approx(1.0)
    assert massing[1]["changed"] == "masses.1.num_floors: 5 -> 8"
    assert detail[0]["score"] < detail[1]["score"] == pytest.approx(1.0)
    assert detail[1]["changed"] == "details.1.facade.windows_per_floor: 3 -> 6"
    agent_renders = [c for c in runner.calls[1:] if c["views"] == ["front"]]
    assert agent_renders[0]["massing_only"] and not agent_renders[-1]["massing_only"]
    assert state["massing_stop_reason"].startswith("silhouette IoU")
    assert state["stop_reason"].startswith("score")
    assert len(asked) == 1 and state["export_result"]["ok"] is True


def test_detail_stage_keeps_best_massing_and_repairs_detail_count(runner, target):
    llm = ScriptedLLM([
        MassingPlan(rationale="", building=layout(num_floors=5)),          # closer
        MassingCritique(assessment="", issues=["?"], matches_goal=False,
                        building=layout(num_floors=2)),                    # worse
        # max_massing_iterations=2 -> stage ends, best (5 floors) is kept
        DetailPlan(rationale="", details=details()[:1]),                   # one entry missing -> repair
        DetailPlan(rationale="", details=details()),
    ])
    state = run_agent(runner, llm, AgentSettings(max_massing_iterations=2, max_detail_iterations=1),
                      None, {"target_images": target, "export_name": "x"})
    assert state["massing_stop_reason"] == "max massing iterations reached"
    assert state["best"]["spec"]["masses"][1]["num_floors"] == 5
    assert "one entry per mass" in llm.calls[3][0][-1]["content"]
    assert state["stop_reason"] == "max detail iterations reached"
    assert state["approved"] is False and "export_result" not in state


def test_declined_approval_never_exports(runner, target):
    llm = ScriptedLLM([MassingPlan(rationale="", building=layout()),
                       DetailPlan(rationale="", details=details())])
    state = run_agent(runner, llm, AgentSettings(score_threshold=0.99), lambda p: False,
                      {"target_images": target, "export_name": "x"})
    assert state["approved"] is False and "export_result" not in state
    assert not any((runner.workspace / "exports").iterdir())


def test_text_only_mode_ends_when_critics_are_satisfied(runner):
    llm = ScriptedLLM([
        MassingPlan(rationale="", building=layout()),
        MassingCritique(assessment="ok", issues=[], matches_goal=True, building=layout()),
        DetailPlan(rationale="", details=details()),
        DetailCritique(assessment="ok", issues=[], matches_goal=True, details=details()),
    ])
    state = run_agent(runner, llm, AgentSettings(), None,
                      {"prompt": "an office tower on a podium", "target_images": {}, "export_name": "x"})
    assert all(h["score"] is None for h in state["history"])
    assert set(state["history"][0]["renders"]) == {"front", "three_quarter"}
    assert state["massing_stop_reason"] == "critic judged the massing a match"
    assert state["stop_reason"] == "critic judged the details a match"


def test_gives_up_after_too_many_invalid_answers(runner, target):
    # the massing planner has no earlier valid spec to fall back to
    llm = ScriptedLLM(["parse error"] * 4)
    with pytest.raises(Exception, match="no valid spec"):
        run_agent(runner, llm, AgentSettings(max_repairs=3), None, {"target_images": target, "export_name": "x"})


BAD = ["parse error"] * 4  # max_repairs=3 -> 4 failed attempts


def test_massing_critic_without_valid_spec_keeps_best_massing(runner, target):
    llm = ScriptedLLM([
        MassingPlan(rationale="", building=layout(num_floors=5)),
        *BAD,                                                              # massing critic never valid
        DetailPlan(rationale="", details=details()),
    ])
    state = run_agent(runner, llm, AgentSettings(max_detail_iterations=1, **NO_SEARCH), None,
                      {"target_images": target, "export_name": "x"})
    assert not llm.outputs
    assert state["fallbacks"] == 1 and state["repairs"] == 3
    assert state["massing_stop_reason"].startswith("no valid spec from the massing critic")
    assert state["best_massing"]["spec"]["masses"][1]["num_floors"] == 5
    assert [h["stage"] for h in state["history"]] == ["massing", "details"]
    assert state["best"]["spec"]["details"][1]["facade"]["windows_per_floor"] == 6
    assert any("kept the best valid massing" in n for n in state["notes"])


def test_detail_planner_without_valid_spec_falls_back_to_blank_details(runner, target):
    llm = ScriptedLLM([MassingPlan(rationale="", building=layout()), *BAD])
    state = run_agent(runner, llm, AgentSettings(max_detail_iterations=1, **NO_SEARCH), None,
                      {"target_images": target, "export_name": "x"})
    assert not llm.outputs
    assert state["fallbacks"] == 1
    assert state["best"]["spec"] == state["best_massing"]["spec"]
    assert state["best"]["spec"]["details"] == [DET, DET]
    assert state["stop_reason"] == "max detail iterations reached"


def test_detail_critic_without_valid_spec_keeps_best_model(runner, target):
    llm = ScriptedLLM([
        MassingPlan(rationale="", building=layout()),
        DetailPlan(rationale="", details=details(tower_windows=3)),
        *BAD,                                                              # detail critic never valid
    ])
    state = run_agent(runner, llm, AgentSettings(score_threshold=0.99, max_detail_iterations=4,
                                                 require_window_match=False, **NO_SEARCH),
                      None, {"target_images": target, "export_name": "x"})
    assert not llm.outputs
    assert state["fallbacks"] == 1 and state["repairs"] == 3
    assert state["stop_reason"].startswith("no valid spec from the detail critic")
    assert state["best"]["spec"]["details"][1]["facade"]["windows_per_floor"] == 3
    assert [h["stage"] for h in state["history"]] == ["massing", "details"]


def test_overruled_critic_without_valid_retry_keeps_its_first_answer(runner, target):
    llm = ScriptedLLM([
        MassingPlan(rationale="", building=layout(num_floors=2)),
        MassingCritique(assessment="looks right", issues=[], matches_goal=True, building=layout(num_floors=2)),
        *BAD,                                                              # retry after the overrule never valid
        DetailPlan(rationale="", details=details()),
    ])
    state = run_agent(runner, llm, AgentSettings(max_detail_iterations=1, **NO_SEARCH), None,
                      {"target_images": target, "export_name": "x"})
    assert not llm.outputs
    assert state["overrules"] == 1 and state["fallbacks"] == 1 and state["repairs"] == 3
    assert state["massing_stop_reason"] == "critic judged the massing a match"
    assert state["best_massing"]["spec"]["masses"][1]["num_floors"] == 2


def test_fallback_can_be_turned_off(runner, target):
    llm = ScriptedLLM([MassingPlan(rationale="", building=layout(num_floors=5)), *BAD])
    with pytest.raises(Exception, match="no valid spec"):
        run_agent(runner, llm, AgentSettings(fallback_to_last_valid=False, **NO_SEARCH), None,
                  {"target_images": target, "export_name": "x"})


def test_massing_critic_overruled_when_iou_is_low(runner, target):
    llm = ScriptedLLM([
        MassingPlan(rationale="", building=layout(num_floors=2)),
        MassingCritique(assessment="looks right", issues=[], matches_goal=True, building=layout(num_floors=2)),
        MassingCritique(assessment="tower too short", issues=["tower"], matches_goal=False, building=layout()),
        DetailPlan(rationale="", details=details()),
    ])
    state = run_agent(runner, llm, AgentSettings(score_threshold=0.99), None,
                      {"target_images": target, "export_name": "x"})
    assert not llm.outputs
    assert state["overrules"] == 1
    retry_msg = llm.calls[2][0][-1]["content"]
    assert "IoU is only" in retry_msg
    # the critic got the overlay image and measured notes
    first_critic = llm.calls[1][0][1]["content"]
    assert any("RED = in the target" in b.get("text", "") for b in first_critic)
    assert state["best_massing"]["spec"]["masses"][1]["num_floors"] == 8


def test_detail_critic_overruled_when_window_rows_differ(runner, target):
    llm = ScriptedLLM([
        MassingPlan(rationale="", building=layout()),
        DetailPlan(rationale="", details=details(tower_windows=3)),
        DetailCritique(assessment="fine", issues=[], matches_goal=True, details=details(tower_windows=3)),
        DetailCritique(assessment="tower rows have 6", issues=["windows"], matches_goal=False, details=details()),
    ])
    state = run_agent(runner, llm, AgentSettings(score_threshold=0.99, max_detail_iterations=4, **NO_SEARCH), None,
                      {"target_images": target, "export_name": "x"})
    assert not llm.outputs
    assert state["overrules"] == 1
    assert "window layouts of the target and your render differ" in llm.calls[3][0][-1]["content"]
    assert state["target_windows"]["signature"] == state["history"][-1]["windows"]["signature"]
    # the planners were given the target's window rows
    planner_text = " ".join(b.get("text", "") for b in llm.calls[0][0][1]["content"])
    assert "Automatic window detection" in planner_text and "rows" in planner_text


def test_roof_search_and_feature_search_fix_what_the_llm_got_wrong(runner):
    truth = TRUTH.model_copy(deep=True)
    truth.masses[1].roof.type = RoofType.hip
    truth.masses[1].roof.height = 3.0
    truth.details[1].has_balconies = True
    truth.details[0].facade.cornice = True
    truth = BuildingSpec.model_validate(truth.model_dump())
    target = {"front": runner.render(truth, views=["front"], resolution=512).renders["front"]}
    llm = ScriptedLLM([
        MassingPlan(rationale="", building=layout()),      # flat tower roof: wrong
        DetailPlan(rationale="", details=details()),       # no balconies, no cornice: wrong
    ])
    # FakeRunner does not frame its images like the real cameras, so the roof region (pba.camera) does
    # not line up with its roofs; the region score is tested on the real mesh in test_search_real_geometry.
    state = run_agent(runner, llm, AgentSettings(max_massing_iterations=1, score_threshold=0.99, roof_score="whole"),
                      None, {"target_images": target, "export_name": "x"})
    best = state["best"]["spec"]
    assert best["masses"][1]["roof"]["type"] == "hip"
    assert best["details"][1]["has_balconies"] and best["details"][0]["facade"]["cornice"]
    assert state["best"]["score"] == pytest.approx(1.0)
    assert any(n.startswith("roof search: mass 1 (tower) roof -> hip") for n in state["notes"])
    assert any("balconies on" in n for n in state["notes"])
    assert state["search_changes"] >= 3 and state["search_renders"] > 10
    assert "VERIFIED" not in " ".join(state["notes"])  # verified list goes to the critic, not notes
    assert "balconies" in state["verified_features"]


def test_stalled_massing_critic_is_nudged_towards_structure(runner, target):
    llm = ScriptedLLM([
        MassingPlan(rationale="", building=layout(num_floors=2)),
        MassingCritique(assessment="", issues=["?"], matches_goal=False, building=layout(num_floors=2, width=12.2)),
        MassingCritique(assessment="", issues=["?"], matches_goal=False, building=layout()),
        DetailPlan(rationale="", details=details()),
    ])
    run_agent(runner, llm, AgentSettings(score_threshold=0.99), None, {"target_images": target, "export_name": "x"})
    first, second = (" ".join(b.get("text", "") for b in llm.calls[k][0][1]["content"]) for k in (1, 2))
    assert "STRUCTURAL change" not in first and "STRUCTURAL change" in second


def test_window_search_climbs_to_the_true_count(runner, target):
    llm = ScriptedLLM([MassingPlan(rationale="", building=layout()),
                       DetailPlan(rationale="", details=details(tower_windows=3))])   # truth: 6
    state = run_agent(runner, llm, AgentSettings(score_threshold=0.99), None,
                      {"target_images": target, "export_name": "x"})
    assert state["best"]["spec"]["details"][1]["facade"]["windows_per_floor"] == 6
    steps = [n for n in state["notes"] if n.startswith("window search: mass 1")]
    assert len(steps) >= 2 and steps[-1].endswith("-> 0)")   # 3 -> 5 -> 6, ending with identical rows
    assert state["best"]["score"] == pytest.approx(1.0)
