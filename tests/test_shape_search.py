"""Agents and shaped buildings (version 12, step 4): samplers, the outline search, the new report
fields, and the roof search finding a dome on a rotunda and the corner size of a rounded block."""

import copy
import random

import pytest

from pba.agent.nodes import layout_of, with_blank_details
from pba.agent.search import flat_roofs, roof_type_candidates, shape_candidates
from pba.shaped import SHAPED_LAYOUTS, sample_shaped
from pba.spec import BuildingSpec, param_report, sample_spec, validate_spec

from .mesh_runner import MeshRunner
from .test_search_real_geometry import both_views, massing_state, run_node


@pytest.fixture
def mesh_runner(tmp_path):
    return MeshRunner(tmp_path / "ws")


@pytest.mark.parametrize("kind", SHAPED_LAYOUTS)
def test_samplers_are_valid_and_deterministic(kind):
    a = [sample_shaped(random.Random(k), kind) for k in range(8)]
    b = [sample_spec(random.Random(k), kind) for k in range(8)]
    assert [s.model_dump() for s in a] == [s.model_dump() for s in b]
    assert any(m.is_shaped() for s in a for m in s.masses)


def test_unknown_kind_is_refused():
    with pytest.raises(ValueError):
        sample_shaped(random.Random(0), "igloo")


def _massing(kind: str, seed: int = 0) -> dict:
    return with_blank_details(layout_of(sample_shaped(random.Random(seed), kind).model_dump(mode="json")))


def test_rectangles_get_no_shape_candidates():
    plain = with_blank_details(layout_of(sample_spec(random.Random(3), "L").model_dump(mode="json")))
    assert all(shape_candidates(plain, i) == [] for i in range(len(plain["masses"])))


def test_shape_candidates_by_family():
    block = _massing("chamfered_block")
    kind = block["masses"][0]["shape"]["kind"]
    own = [c["masses"][0]["shape"] for _, c in shape_candidates(block, 0)]
    assert own and all(sh["kind"] == kind for sh in own)                  # the planner's kind is kept
    assert {sh["corners"] for sh in own} == {"all", "front"}
    labels = [label for label, _ in shape_candidates(block, 0, kinds=True)]
    assert any("plain rectangle" in l for l in labels)
    assert any("rounded" in l for l in labels) and any("chamfered" in l for l in labels)
    pav = _massing("pavilion")
    assert {(c["masses"][0]["shape"] or {}).get("kind") for _, c in shape_candidates(pav, 0)} == {"polygon"}
    kinds = {(c["masses"][0]["shape"] or {}).get("kind") for _, c in shape_candidates(pav, 0, kinds=True)}
    assert {"polygon", "circle"} <= kinds
    rot = _massing("rotunda")
    assert shape_candidates(rot, 0) == []                                 # a circle has nothing to measure
    court = _massing("courtyard")
    courts = {c["masses"][0]["shape"]["court"] for _, c in shape_candidates(court, 0) if c["masses"][0]["shape"]}
    assert courts and all(0.3 <= v <= 0.7 for v in courts)


def test_shape_candidates_drop_what_the_roof_forbids():
    rot = _massing("rotunda", 1)
    rot["masses"][0]["roof"] = {"type": "dome", "height": 6.0, "ridge_axis": "x", "parapet_height": 0.6, "profile": "onion"}
    rot["masses"][0]["width"] = rot["masses"][0]["depth"] = 16.0
    spec, errs = validate_spec(rot)
    assert not errs, errs
    for _, c in shape_candidates(spec.model_dump(mode="json"), 0, kinds=True):
        assert validate_spec(c)[1] == []                     # a near-square box may keep its dome


def test_flat_roofs_clears_a_dome_profile():
    rot = _massing("rotunda", 1)
    rot["masses"][0]["roof"] = {"type": "dome", "height": 6.0, "ridge_axis": "x", "parapet_height": 0.6, "profile": "onion"}
    flat = flat_roofs(rot)
    assert flat["masses"][0]["roof"]["profile"] is None and validate_spec(flat)[1] == []


def test_param_report_has_shape_fields():
    a = sample_shaped(random.Random(0), "chapel")
    b = BuildingSpec.model_validate({**a.model_dump(), "masses": [{**m.model_dump(), "shape": None, "roof": {"type": "flat"}}
                                                                 for m in a.masses]})
    rep = param_report(b, a)
    assert rep["shape_kinds_correct"] is False and rep["shape_feature_accuracy"] < 1.0
    assert param_report(a, a)["shape_kinds_correct"] is True and param_report(a, a)["shape_feature_accuracy"] == 1.0


def test_roof_search_puts_a_dome_on_a_rotunda(mesh_runner):
    truth = BuildingSpec.model_validate({
        "masses": [{"name": "rotunda", "width": 18, "depth": 18, "num_floors": 2, "shape": {"kind": "circle"},
                    "roof": {"type": "dome", "height": 8.0}}],
        "details": [{"facade": {"windows_per_floor": 5, "window_width": 1.0}}]})
    targets = both_views(mesh_runner, truth)
    start = flat_roofs(with_blank_details(layout_of(truth.model_dump(mode="json"))))
    up = run_node(mesh_runner, "roof_search", massing_state(mesh_runner, start, targets), palette_fit=False, roof_sweeps=1)
    roof = up["spec"]["masses"][0]["roof"]
    assert roof["type"] == "dome" and abs(roof["height"] - 8.0) <= 2.0


def test_shape_search_finds_the_corner_size(mesh_runner):
    truth = BuildingSpec.model_validate({
        "masses": [{"name": "block", "width": 24, "depth": 16, "num_floors": 4,
                    "shape": {"kind": "rounded", "corner": 0.4}, "roof": {"type": "flat"}}],
        "details": [{"facade": {"windows_per_floor": 6}}]})
    targets = both_views(mesh_runner, truth)
    start = with_blank_details(layout_of(truth.model_dump(mode="json")))
    start["masses"][0]["shape"] = {"kind": "rounded", "corner": 0.2, "corners": "all", "sides": 8, "court": 0.5}
    up = run_node(mesh_runner, "roof_search", massing_state(mesh_runner, start, targets), palette_fit=False, roof_sweeps=0)
    shape = up["spec"]["masses"][0]["shape"]
    assert any("shape search" in n for n in up["notes"])
    assert shape["kind"] == "rounded" and abs(shape["corner"] - 0.4) <= 0.1
    off = run_node(mesh_runner, "roof_search", massing_state(mesh_runner, copy.deepcopy(start), targets),
                   palette_fit=False, roof_sweeps=0, shape_search=False)
    assert "spec" not in off or off["spec"]["masses"][0]["shape"]["corner"] == 0.2
