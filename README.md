# Agentic Procedural Buildings

**Vision-LLM agents that rebuild 3D buildings in Blender from a picture or a sentence.**

Planner and critic agents, orchestrated with **LangGraph**, write and revise a parametric building program. Blender is reached only through a **Model Context Protocol (MCP)** server. The agents work coarse to fine: first the massing (volumes, storeys, roofs), then the facade and roof details. Where a vision model is unreliable, such as counting windows or telling a flat roof from a front-facing gable, the system measures and searches instead of guessing. A human approves before anything is exported.

This is *inverse procedural modelling*: given an image, recover the procedural parameters that produce it.

![Example buildings produced by the generator](docs/gallery.png)

## Features

The geometry is plain Python (`pba/geometry.py`, `pba/footprint.py`), unit-tested without Blender. Blender only writes the meshes and renders them.

- **Massing:** up to 6 masses. L, T and U plans, podium and tower, stepped setbacks.
- **Footprints:** rectangles, chamfered or rounded corners, regular polygons (5 to 12 sides), circles and courtyard blocks.
- **Roofs:** flat with parapet, gable (either direction), hip, mansard, domes (round, onion, pointed) and spires.
- **Facades:** window grids, storefronts, cornices, floor bands, pilasters, doors and balconies, plus dormers, chimneys and rooftop units.
- **Building types:** houses with porches, steps, bay windows and garages; townhouse rows with party walls and stoops; strip malls and plaza malls with canopies, sign bands and glazed fronts.
- **Columns and bays:** porticos (square, round or classical columns, with a pediment or a flat top, up to a giant order), colonnades, and angled, box or round bay windows and oriels.
- **Materials:** optional wall and roof finishes (brick, stone, stucco, siding, tile, shingle, slate, metal) with weathering, UVs and procedural Eevee/Cycles materials. Workbench and every measurement render keep the flat colours.

| House, townhouse row, strip mall, plaza mall | Shaped footprints, domes and spires |
|---|---|
| ![House, townhouse row, strip mall and plaza mall](docs/building_types.png) | ![A rounded corner block with a round corner tower, an octagonal pavilion, a courtyard block, a domed rotunda and a chapel with a spire](docs/shaped_footprints.png) |
| **Porticos, colonnades and bay windows** | **Finishes in Cycles** |
| ![A town hall with a classical portico, shops behind a colonnade with oriels above, a house with round bays](docs/columns_and_bays.png) | ![A house, a townhouse row and a strip mall with finishes, Cycles](docs/materials_cycles.png) |

*The first three figures are drawn by the numpy test renderer (`tests/mesh_runner.py`, which matches Blender Workbench silhouettes at IoU ≥ 0.999); the last is Cycles. Every new feature is an optional field: an older spec gives the same mesh, vertex for vertex, which tests check against recorded hashes.*

## How it works

```mermaid
flowchart LR
    U[Prompt or target image] --> MP[Massing planner]
    MP --> R[Renderer]
    R -->|stage 1| MC[Massing critic]
    MC -->|revise| R
    MC -->|massing frozen| RS[Roof search]
    RS --> DP[Detail planner]
    DP --> FS[Window and feature search]
    FS --> R
    R -->|stage 2| DC[Detail critic]
    DC -->|revise| R
    DC -->|done| H{Human approval}
    H -->|yes| E[Export .blend]
    R & RS & FS & E -.->|MCP tools| S[(MCP server)] --> B[Blender, headless]
```

1. **Massing.** A planner proposes the volumes, storeys, roofs and footprint shapes. A critic compares renders with the target, using a silhouette overlay and measurements, and revises until the silhouette matches.
2. **Roof search.** Every roof type, ridge direction and height is rendered and scored inside the region where that roof can appear. U-plan wings are searched as a pair, the palette is measured from the target, and footprint outlines are refined.
3. **Details.** A planner chooses the facade and roof details. A search settles the window count and each on/off feature by rendering the alternatives, and a critic makes the remaining corrections.
4. **Approval.** The run pauses (LangGraph `interrupt`) before the only state-changing tool, the export.

The LLM chooses types, styles and counts. Sizes come from code, measurements or search. The measurements given to the agents are a window detector (storeys, windows per row and their positions), a silhouette diff, and the directions of the walls along the base of the three-quarter view, which reveal cut corners, polygons and curves.

## Example

**From an image.** The target is a podium tower. The massing critic raises the front-view silhouette IoU from 0.51 to 0.95 in three iterations (red: missing, blue: extra), then the details are added:

![Reconstruction of a podium tower: target, massing iterations with silhouette overlays, final result](docs/reconstruction.png)

```bash
python -m pba.cli --target-front eval/targets/t004_front.png \
                  --target-three-quarter eval/targets/t004_three_quarter.png
```

**From a sentence.** The same agents run without a target image, and the critic checks the render against the description:

```bash
python -m pba.cli --prompt "a U-shaped civic building with a mansard roof, dormers and a cornice"
```

Each run keeps a full log in `workspace/runs/` (specs, renders, overlays, measurements and critic notes).

## Results

**Main benchmark:** 24 synthetic buildings with known parameters, six layout types, `gpt-5.6-luna`, 4 massing and 2 detail iterations. This full run dates from version 4. Later versions were checked with the quick runs below.

| Metric | Result |
|---|---|
| Silhouette IoU, massing planner alone → final | 0.81 → 0.92 |
| Number of masses correct | 91% |
| Tallest storey count exact | 91% |
| Overall aspect-ratio error | 1.8% |
| Roof types correct (all masses) | 59% |
| Main-mass windows per floor exact | 59% |
| Detail feature accuracy (8 features) | 0.80 |
| Runs completed | 22 of 24 |
| Time per building | ~80 s |

**Latest LLM runs** (2026-12-13, `gpt-5.6-luna`, Blender 5.3.1 Workbench, one run each, compared with the first run of the same targets):

| | Before | Version 13 |
|---|---|---|
| Quick benchmark (6 rectangular buildings): roof types correct | 2/6 (version 5) | **6/6** |
| Quick benchmark: massing IoU after the critic | 0.94 (version 5) | 0.92 |
| Shaped buildings (6 targets): footprint kinds correct | 3/6 (version 12) | **4/6** |
| Shaped buildings: roof types correct | 5/6 (version 12) | 4/6 |
| Shaped buildings: shape feature accuracy (7 features) | 0.91 (version 12) | 0.95 |

**Offline search benchmarks** (no LLM, the real search through the real MCP server, starting from planner-like errors):

- **Roofs:** started from the true massing with every roof flat, the roof search gets every roof right on 23 of 24 buildings (13 of 24 with the version 4 search).
- **Windows:** with every window count off by 1 to 3, the window search restores the main mass's count on 23 of 24 (was 17).
- **Wing roofs** on 36 L, T and U plans whose wings are drawn too shallow: 26 of 36 roof sets right.
- **Shaped footprints** drawn as plain rectangles (the most common planner mistake): the wall-direction measurement recovers the right kind on 13 of 18 (was 0). It flags 50 of 50 held-out shaped buildings and 0 of 100 rectangles.

The main lesson, repeated across versions: the vision critics are good at saying that something is wrong but poor at saying what or by how much. Measurements and render-and-test search did more than any prompt change. One LLM run per version is a small sample, because the planner's massing changes from run to run.

## Quick start

Requires Python 3.10+, Blender 4.x or 5.x, and an OpenAI API key for a vision-capable model.

```bash
git clone https://github.com/ihossain-cu/agentic-procedural-buildings && cd agentic-procedural-buildings
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add OPENAI_API_KEY and PBA_MODEL; set BLENDER_PATH if blender is not on PATH

pytest -q                   # 518 tests; no Blender or API key needed
python -m pba.smoke         # renders the example buildings into workspace/runs/
```

Benchmarks:

```bash
python -m eval.make_targets --n 24 --seed 0                  # synthetic targets with ground truth
python -m eval.run_eval --out eval/results --limit 6         # quick benchmark (drop --limit for all 24)
python -m eval.shaped --scenario planner                     # offline shaped-footprint benchmark, no LLM
python -m eval.wing_roofs --scenario visible                 # offline wing-roof benchmark, no LLM
```

**MCP server.** Any MCP client can use the tools:

```json
{
  "mcpServers": {
    "procedural-buildings": {
      "command": "/path/to/agentic-procedural-buildings/.venv/bin/python",
      "args": ["-m", "pba.mcp_server"],
      "cwd": "/path/to/agentic-procedural-buildings",
      "env": {"PBA_WORKSPACE": "/path/to/agentic-procedural-buildings/workspace"}
    }
  }
}
```

| Tool | Kind | Purpose |
|---|---|---|
| `get_building_schema`, `validate_building` | read-only | Spec schema; check a spec (errors written for an LLM to fix) |
| `render_building` | sandboxed | Build and render in Blender (optionally massing only) |
| `compare_to_target`, `diagnose_difference` | read-only / sandboxed | IoU and SSIM; overlay of where the silhouettes differ |
| `count_windows`, `wall_directions` | read-only | Window rows and spacing; wall directions along the base |
| `score_variants`, `fit_palette` | sandboxed | Render and score up to 40 candidates in one Blender process; measure the palette |
| `export_blend` | destructive | Save a `.blend` (the agent asks a human first) |

**Scenes of many buildings.** Buildings carry a placement, identical buildings share one mesh, and `render_scene` renders many of them in one Blender scene (`python -m pba.stress --n 200 --distinct 20`). This is what [agentic-procedural-urban](https://github.com/ihossain-cu/agentic-procedural-urban) uses, together with [agentic-procedural-plants](https://github.com/ihossain-cu/agentic-procedural-plants), to build towns.

## Version history

| Version | Change | Headline effect |
|---|---|---|
| 1 | Planner and critic, two stages | Massing IoU 0.82, storey count exact 50% |
| 2 | Measurement tools: window detector, silhouette overlay | Storey count 50% → 100%, aspect error 0.12 → 0.02 |
| 3 | Render-and-test search for roofs and features | Mass count 67% → 83% |
| 4 | Roof type and height searched together; window-count search | Massing IoU 0.92, 84 s per building |
| 5 | Roof scoring sees chimneys and colours; windows matched by position; U wings mirrored | Offline roofs 13/24 → 22/24, windows 17/24 → 23/24 |
| 6 | Each roof scored only where it can appear | Quick-run roofs 2/6 → 4/6 |
| 7 | U plans rebuilt from blocks side by side | Mass count 83% → 100% |
| 8 | Houses, townhouse rows and malls (porches, steps, bays, units, canopies) | New building types; older specs unchanged |
| 9 | Building-type samplers and type-aware search | Types sampled and searched |
| 10 (pba 0.4) | Finishes, UVs and procedural materials | Workbench renders differ by 0 pixels |
| 11 | U wings searched as a pair; palette measured from the target | Quick-run roofs 3/6 → 5/6 |
| 12 (pba 0.5–0.8) | Shaped footprints, domes, spires, porticos, colonnades, bays; outline search | Shaped kinds 3/6, roofs 5/6 |
| 13 (pba 0.9) | Wall-direction measurement guides planner, critic and search | Shaped kinds 3/6 → 4/6; quick-run roofs 6/6 |

The full notes for each version, with every table, ablation and failure analysis, are in [docs/DETAILS.md](docs/DETAILS.md).

## Project layout

```
pba/spec.py            building specification (Pydantic), validation, samplers, evaluation report
pba/geometry.py        building geometry in plain Python: one merged mesh per building
pba/footprint.py       outlines for shaped masses (chamfered, rounded, polygon, circle, courtyard)
pba/typologies.py      house, townhouse row and mall samplers; pba/shaped.py: shaped samplers
pba/materials.py       finishes and material descriptors
pba/measure.py         window detection, silhouette diagnosis, wall directions
pba/mcp_server.py      MCP server exposing Blender
pba/agent/             LangGraph graph, agent nodes, prompts, searches, MCP client
blender/               mesh writing, rendering and procedural materials (run inside Blender)
eval/                  benchmark targets and evaluation
tests/                 518 tests: geometry, stand-in renderer, scripted LLM, Blender fixtures
```

## Limitations

- **Synthetic targets only.** Real facade photos would need segmentation and a camera estimate.
- **Roofs and windows are the weakest metrics** in the full benchmark (59% each). The full 24-building run has not been repeated since version 4.
- **Shaped footprints:** courtyards cannot be measured, because their outline is a rectangle. A large chamfer on a squarish block reads the same as an octagon.
- **Simplified forms:** domes and spires have no drum or lantern, columns have no fluting, colonnades have no arches, and gables do not intersect (a cross-shaped roof is two gables). Dormers are not built on shaped roofs.
- **Bay windows and canopies** confuse the window detector's counts per row, so window search is less reliable on houses and malls.
