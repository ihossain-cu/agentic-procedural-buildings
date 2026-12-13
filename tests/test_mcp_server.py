import json
from pathlib import Path

import anyio
import pytest

from pba.agent.tools import McpTools
from pba.mcp_server import create_server
from pba.spec import BuildingSpec

GOOD = BuildingSpec().model_dump(mode="json")


def run(coro_fn, runner, **kw):
    async def main():
        async with McpTools.in_process(create_server(runner, **kw)) as tools:
            return await coro_fn(tools)
    return anyio.run(main)


def test_tools_are_listed_with_annotations(runner):
    async def body(tools):
        return {t.name: t.annotations for t in (await tools.client.list_tools()).tools}

    tools = run(body, runner)
    assert set(tools) == {"get_building_schema", "validate_building", "render_building",
                          "compare_to_target", "diagnose_difference", "count_windows", "score_variants",
                          "fit_palette", "export_blend", "wall_directions"}
    assert tools["export_blend"].destructive_hint is True
    assert tools["wall_directions"].read_only_hint is True
    assert tools["fit_palette"].destructive_hint is False and tools["fit_palette"].read_only_hint is False
    assert tools["get_building_schema"].read_only_hint is True


def test_schema_and_validation(runner):
    async def body(tools):
        schema = await tools.call("get_building_schema", {})
        bad = await tools.call("validate_building", {"spec": {**GOOD, "masses": GOOD["masses"] * 2}})
        good = await tools.call("validate_building", {"spec": GOOD})
        return schema, bad, good

    schema, bad, good = run(body, runner)
    assert {"masses", "details", "palette"} <= set(schema["properties"])
    assert "MassLayout" in json.dumps(schema)
    assert bad["ok"] is False and "one entry per mass" in bad["errors"][0]
    assert good["ok"] is True


def test_render_massing_only_and_compare(runner):
    async def body(tools):
        full = await tools.call("render_building", {"spec": GOOD, "views": ["front"]})
        mass = await tools.call("render_building", {"spec": GOOD, "views": ["front"], "massing_only": True})
        cmp = await tools.call("compare_to_target", {"render_path": mass["renders"]["front"],
                                                     "target_path": full["renders"]["front"]})
        return full, mass, cmp

    full, mass, cmp = run(body, runner)
    assert [c["massing_only"] for c in runner.calls] == [False, True]
    rendered = json.loads((Path(mass["renders"]["front"]).parent / "spec.json").read_text())
    assert rendered["details"][0]["facade"]["windows_per_floor"] == 0
    assert cmp["iou"] == pytest.approx(1.0)   # same silhouette
    assert cmp["ssim"] < 1.0                  # but the windows are missing


def test_render_rejects_invalid_spec_without_calling_blender(runner):
    async def body(tools):
        bad = {**GOOD, "details": [{**GOOD["details"][0], "door_height": 9}]}
        return await tools.call("render_building", {"spec": bad})

    out = run(body, runner)
    assert out["ok"] is False and runner.calls == []


def test_compare_refuses_files_outside_workspace(runner, tmp_path):
    outside = tmp_path / "secret.png"
    outside.write_bytes(b"x")

    async def body(tools):
        return await tools.call("compare_to_target", {"render_path": str(outside), "target_path": str(outside)})

    assert run(body, runner)["ok"] is False


def test_export_name_is_sanitised(runner):
    async def body(tools):
        bad = await tools.call("export_blend", {"spec": GOOD, "name": "../../etc/x"})
        good = await tools.call("export_blend", {"spec": GOOD, "name": "house_01"})
        return bad, good

    bad, good = run(body, runner)
    assert bad["ok"] is False
    assert good["ok"] is True and good["path"].endswith("exports/house_01.blend")


def test_diagnose_and_count_windows_tools(runner):
    tall = {**GOOD, "masses": [{**GOOD["masses"][0], "num_floors": 5}]}

    async def body(tools):
        a = await tools.call("render_building", {"spec": GOOD, "views": ["front"]})
        b = await tools.call("render_building", {"spec": tall, "views": ["front"]})
        diag = await tools.call("diagnose_difference", {"render_path": a["renders"]["front"],
                                                        "target_path": b["renders"]["front"]})
        count = await tools.call("count_windows", {"image_path": b["renders"]["front"]})
        return diag, count

    diag, count = run(body, runner)
    assert Path(diag["overlay"]).is_file() and diag["iou"] < 1.0
    assert any("missing" in n for n in diag["notes"])
    assert len(count["rows"]) == 5 and "5 rows" in count["summary"]


def test_score_variants_ranks_candidates(runner):
    tall = {**GOOD, "masses": [{**GOOD["masses"][0], "num_floors": 5}]}
    bad = {**GOOD, "masses": GOOD["masses"] * 2}

    async def body(tools):
        target = (await tools.call("render_building", {"spec": GOOD, "views": ["front"]}))["renders"]["front"]
        return await tools.call("score_variants", {"specs": [tall, GOOD, bad], "target_images": {"front": target}})

    out = run(body, runner)["results"]
    assert out[1]["iou"] == pytest.approx(1.0) and out[1]["detail_error"] == pytest.approx(0.0)
    assert out[0]["iou"] < 1.0 and out[0]["detail_error"] > 0
    assert out[2]["ok"] is False


def test_score_variants_roof_region(runner):
    pitched = {**GOOD, "masses": [{**GOOD["masses"][0], "roof": {"type": "gable", "height": 3.0}}]}

    async def body(tools):
        target = (await tools.call("render_building", {"spec": GOOD, "views": ["front"]}))["renders"]["front"]
        return await tools.call("score_variants", {"specs": [GOOD, pitched], "target_images": {"front": target},
                                                   "roof_region_mass": 0}), \
            await tools.call("score_variants", {"specs": [GOOD], "target_images": {"front": target},
                                                "roof_region_mass": 3})

    out, bad = run(body, runner)
    same, other = out["results"]
    assert same["roof_iou"] == pytest.approx(1.0) and same["roof_detail_error"] == pytest.approx(0.0)
    assert 0.0 <= other["roof_iou"] <= 1.0 and other["roof_detail_error"] >= 0.0   # FakeRunner draws no roofs
    assert bad["results"][0]["ok"] is False and "not a mass index" in bad["results"][0]["errors"][0]
