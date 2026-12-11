"""Samplers for houses, townhouse rows, strip malls and shopping plazas, and the type-aware search."""

import random

import pytest

from pba.agent.search import feature_candidates, type_toggles, window_count_candidates
from pba.geometry import build_building
from pba.spec import FEATURES_EXT, BuildingSpec, param_report, sample_spec
from pba.typologies import BUILDING_TYPE, TYPOLOGIES, sample_typology

from .test_geometry import outward_ok

NEW_WORDS = ("porch", "front_steps", "bay_windows", "garage_door", "party_walls", "canopy", "sign_band",
             "curtain_wall", "units")


@pytest.mark.parametrize("kind", TYPOLOGIES)
def test_samples_are_valid_typed_and_within_budget(kind):
    for seed in range(25):
        s = sample_typology(random.Random(seed), kind)
        assert s.building_type == BUILDING_TYPE[kind]
        g, _ = build_building(s.build_payload())
        assert len(g.faces) < 2500 and outward_ok(g)
        assert min(v[2] for v in g.verts) >= -0.01


@pytest.mark.parametrize("kind", TYPOLOGIES)
def test_same_seed_same_building(kind):
    a = sample_typology(random.Random(7), kind).model_dump_json()
    assert sample_typology(random.Random(7), kind).model_dump_json() == a
    assert sample_spec(random.Random(7), kind).model_dump_json() == a      # sample_spec hands types over


def test_types_use_their_details():
    house = [sample_typology(random.Random(k), "house") for k in range(30)]
    assert any(d.porch for s in house for d in s.details) and any(d.garage_door for s in house for d in s.details)
    rows = [sample_typology(random.Random(k), "townhouse_row") for k in range(10)]
    assert all(s.details[0].units >= 3 and s.details[0].party_walls and s.side_windows(0) == 0 for s in rows)
    plaza = sample_typology(random.Random(0), "plaza_mall")
    assert {d.facade_side for d in plaza.details[1:3]} == {"left", "right"}
    strip = sample_typology(random.Random(0), "strip_mall")
    assert strip.details[0].facade.storefront and strip.details[0].facade.sign_band


def test_unknown_kind_is_explained():
    with pytest.raises(ValueError, match="unknown kind"):
        sample_spec(random.Random(0), "castle")


def test_generic_buildings_are_searched_as_before():
    for k in range(20):
        s = sample_spec(random.Random(k)).model_dump(mode="json")
        labels = [lab for i in range(len(s["masses"])) for lab, _, _ in feature_candidates(s, i)]
        assert not any(w in lab.split() for lab in labels for w in NEW_WORDS)   # "units", not "rooftop_units"
        assert all(type_toggles(s, i) == [] for i in range(len(s["masses"])))


def test_typed_buildings_get_type_toggles():
    for kind, words in (("house", ("porch", "front_steps")), ("townhouse_row", ("party_walls", "units")),
                        ("strip_mall", ("canopy", "sign_band", "units"))):
        s = sample_typology(random.Random(3), kind).model_dump(mode="json")
        labels = " ".join(lab for lab, _, _ in feature_candidates(s, 0))
        assert all(w in labels for w in words), (kind, labels)


def test_window_search_steps_by_whole_units():
    s = sample_typology(random.Random(3), "townhouse_row").model_dump(mode="json")
    u = s["details"][0]["units"]
    for _, cand in window_count_candidates(s, 0):
        assert cand["details"][0]["facade"]["windows_per_floor"] % u == 0


def test_report_scores_type_and_type_features_apart():
    a = sample_typology(random.Random(1), "house")
    b = BuildingSpec.model_validate({**a.model_dump(), "building_type": "generic"})
    rep = param_report(b, a)
    assert rep["building_type_correct"] is False and rep["type_feature_accuracy"] == 1.0
    assert len(FEATURES_EXT) == 10
