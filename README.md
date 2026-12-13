# Agentic Procedural Buildings

**Vision-LLM agents that reconstruct 3D buildings in Blender from a picture or a sentence.**

Planner and critic agents, orchestrated with **LangGraph**, write and revise a parametric building program. Blender is exposed to them through a **Model Context Protocol (MCP)** server. The agents work coarse to fine: first the massing (volumes, storeys, roofs), then the facade and roof details. Where a vision model is unreliable (counting windows, telling a flat roof from a front-facing gable), the system measures and searches instead of guessing. A human approves before anything is exported.

This is *inverse procedural modelling*: given an image, recover the procedural parameters that produce it.

![Example buildings produced by the generator](docs/gallery.png)

## How it works

![Reconstruction of a podium tower: target, massing iterations with silhouette overlays, final result](docs/reconstruction.png)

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

1. **Massing stage.** A planner proposes the building's volumes (wings, podium and tower, setback tiers), storeys and roofs. A critic compares renders with the target, using a silhouette overlay and measured differences, and revises until the silhouette matches.
2. **Roof search.** Every roof type, ridge direction and height is rendered and scored against the target. The best is kept.
3. **Detail stage.** A planner chooses the facade and roof details. A search then settles the window count and each on/off feature by rendering the alternatives. A critic makes the remaining corrections.
4. **Approval.** The run pauses (LangGraph `interrupt`) before the only state-changing tool, the export.

### What the generator can build

- Up to 6 masses: L, T and U plans, podium + tower, stepped setbacks
- Footprints that are rectangles, or (version 12) have chamfered or rounded corners, are regular polygons, circles, or courtyard blocks
- Flat (with parapet), gable (either orientation), hip and mansard roofs; domes (round, onion, pointed) and spires (version 12)
- Window grids, storefronts, cornices, floor bands, pilasters, doors, balconies
- Dormers, chimneys, rooftop mechanical units
- Porticos (pediment or flat, square, round or classical columns, one or more storeys), colonnades, box and round bay windows and oriels (version 12)
- Houses, townhouse rows and shopping malls (version 8, below): porches, front steps, bay windows, garage doors, a facade split into units with party walls, shop canopies and sign bands, glazed fronts, and wings whose facade faces a courtyard

## Results

Benchmark: 24 synthetic buildings with known parameters, balanced over six layout types. Model: `gpt-5.6-luna`; 4 massing and 2 detail iterations.

| Metric | Result |
|---|---|
| Runs completed | 22 of 24 (2 stopped when the LLM failed to produce a valid spec after 3 repairs) |
| Silhouette IoU, massing planner alone → final | 0.81 → 0.92 |
| Number of masses correct | 91% |
| Tallest storey count exact | 91% |
| Stacking (tower / setback) correct | 91% |
| Overall aspect-ratio error | 1.8% |
| Roof types correct (all masses) | 59% |
| Main-mass windows per floor exact | 59% |
| Detail feature accuracy (8 features) | 0.80 |
| Time per building | ~80 s |

By layout, single blocks, podium towers and setbacks are reconstructed most reliably (IoU 0.94–0.96). U plans are hardest: two identical wings leave no trace in the front outline, so one is sometimes lost.

### What changed between versions

Each version was evaluated on the same six-building validation set, and the next change came from reading the failure logs.

| Version | Change | Effect |
|---|---|---|
| 1 | Planner + critic, two stages | Massing IoU 0.82; storey count exact 50%; aspect error 0.12 |
| 2 | Measurement tools: window detector (storeys, windows per floor), silhouette overlay, stopping guards | Storey count 50% → 100%; aspect error 0.12 → 0.02; IoU gained by the critic 0.03 → 0.15 |
| 3 | Render-and-test search for roofs and on/off features; window spacing reveals hidden wings | Mass count 67% → 83% |
| 4 | Roof type × height searched jointly; window-count search; shorter detail critic | Massing IoU 0.92; time per building down from 92 s to 84 s |

The clearest lesson: the vision critics were good at saying something was wrong, but poor at saying what or by how much. Giving them measurements (where the silhouette differs, how many windows each row has) and replacing guesses with render-and-test search did more than any prompt change. The detail critic consistently added less than 0.01 to the image score, so it was cut back.

### Search fixes for roofs, windows and U plans (version 5, not yet benchmarked)

The three weakest results above (roof types 59%, windows per floor 59%, lost U-plan wings) were traced to the searches, not the LLM. To isolate them, each search was run on its own from the **true** massing, with a numpy stand-in for Blender (`tests/mesh_runner.py`: the real mesh, the same cameras, flat colours; on the five Blender fixtures in `tests/data` it matches the silhouette at IoU ≥ 0.999 and finds identical window rows). Targets: the 24 benchmark buildings (`--seed 0`) and 36 more (`--seed 1`).

| Search, started from | Before | After |
|---|---|---|
| Roof search, true massing, every visible roof flat (24 benchmark buildings) | 13/24 | 22/24 |
| Same, 36 more buildings | 18/36 | 30/36 |
| Same, widths and depths ±5% and palette colours ±30 (36 buildings) | 18/36 | 25/36 |
| Window search, true spec, every count off by 1–3 (24 benchmark buildings): main mass exact | 17/24 | 23/24 |
| Same, 36 more buildings | 22/36 | 35/36 |
| U plan with its left wing removed: wing restored (20 U plans, with and without noise) | 0/20 | 20/20 |
| L and T plans: wing wrongly added (40 runs) | – | 0/40 |

What was wrong, and what changed:

- **Roofs: chimneys and rooftop units.** Roofs were scored on bare massing renders against a target that shows chimneys and rooftop units. A low pitched roof covering the units fitted the outline better than the true flat roof. Every roof shape is now also scored with 1–3 rooftop units and 1–2 chimneys; these are removed again before the detail stage.
- **Roofs: hidden by the outline.** A wing's roof in front of a taller main body lies inside the building's outline, so silhouette IoU cannot see it. The roof score is now IoU − 4 × `detail_error` (the blurred colour difference), which sees roof-coloured against wall-coloured pixels. On 40 roofs scored offline, IoU alone picked the right type 16 times, with attachments 28, with the colour term 37 (36 with a palette 30 levels off).
- **Roofs: heights and order.** Types are now compared on a ladder of eight heights (0.1–0.55 × the smaller footprint side), the winner's height is refined by hill-climbing, and all roofs get a second pass, because a roof chosen while a neighbour's was still wrong can absorb that error.
- **Windows.** The window search compared only the number of windows per row. When a wing hides part of the main facade, 10 and 11 windows can both leave 7 visible, and a wrong wing count could be balanced by a wrong main count. Rows are now compared by window positions as well (`measure.layout_distance`), and all masses are searched twice.
- **U plans.** Before the roof search, a lone off-centre wing is mirrored across the main body and kept if the score improves by more than 0.01. This needs the three-quarter target: in the front view a second identical wing changes nothing.

Cost: the roof search now renders about 175 candidates per building (singles 96, L/T 230, U 340) instead of about 25. In Blender (Workbench, 512 px) it takes 57 s per building on average: 15–18 s for single blocks and podium towers, 65–105 s for L, T, U and setback plans. That is most of the rise in time per building from about 84 s to about 141 s.

### Roof search scored where each roof can appear (version 6)

The quick benchmark of version 5 (`eval.run_eval --limit 6`, Blender, `gpt-5.6-luna`) found roof types correct on only 2 of 6 buildings. Started from the true massing the search was right, so the cause was the massing it is given. The planner's wings are often too shallow (t001: 6 m deep instead of 14.1 m) and its main blocks too narrow or off-centre. The roof score compared whole images, so the roof that best filled those gaps won: a tall hip on a shallow wing, a gable on a podium.

The roof search now compares each candidate only inside the region where that mass's roof can appear: the box over its footprint (plus overhang), from 0.5 m below its wall top to above the tallest roof searched, projected with the render cameras (`pba/camera.py`, the Blender cameras in pure Python). `AgentSettings.roof_score = "whole"` (or `eval.run_eval --roof-score whole`) restores the old score.

| Roof search, all roofs correct | Whole image | Roof region |
|---|---|---|
| True massing, every roof flat at the start (24 benchmark buildings, test renderer against the Blender targets) | 21/24 | 23/24 |
| LLM massing from the version 5 quick run (6 buildings, same setup) | 2/6 | 3/6 |
| Quick benchmark in Blender with the LLM (6 buildings) | 2/6 (v5) | 4/6 (v6) |

Quick benchmark, version 5 → 6: massing IoU 0.936 → 0.933, mass count 83% → 83%, main-mass windows per floor 50% → 67%, feature accuracy 0.69 → 0.79, 141 s per building in both. Six buildings and one LLM run each are a small sample: of the two extra correct roofs, t002 (mansard wing) comes from the region score, while t005 is correct because the planner stacked the setback tiers this time. Still wrong: t001, where the planner's wing is 5.5 m deep against 14.1 m and the search keeps a hip on it instead of a mansard, and t003, the U plan whose second wing is lost because the main block is drawn 3 m off-centre, so mirroring across it puts the wing outside the building. Both need the massing fixed first; see the footprint-search note below.

### U plans drawn as two blocks side by side (version 7)

In both quick runs above the planner drew the U plan t003 as a main block shifted to one side plus one wing: from the front, the second wing leaves no trace. The wing search mirrored that wing across the off-centre main block, which put it outside the building, so it was rightly rejected. The wing search now also tries rebuilding 2–3 side-by-side ground masses as a U plan over the same overall footprint (`search.u_plan_candidates`: 18–27 layouts over wing width, main-body depth and wing depth) and keeps one if the score gains more than 0.005 (`AgentSettings.u_plan_min_gain`). Offline, from the planner's massing of both runs, t003 was rebuilt with three masses and the right roofs, and nothing changed on the other five buildings. On every true L and T plan of the 24 benchmark buildings, the best U plan scores at least 0.04 below the truth.

Quick benchmark in Blender (one LLM run, 6 buildings), version 6 → 7: mass count correct 83% → 100% (t003 rebuilt as a U plan for the first time), main-mass windows per floor 67% → 83%, roof types 4/6 → 3/6, feature accuracy 0.79 → 0.77, massing IoU 0.933 → 0.924, time per building 141 → 163 s (roof search 57 → 70 s; t003 now renders 438 candidates). The roof types moved because the planner's massing differs from run to run: this time its T-plan wing was 6 m deep against 14.7 m (hip found instead of mansard), its L-plan wing got a gable, and t003's two rebuilt wings got different roofs (gable, mansard; truth flat) because the coarse U layout (main body 7.3 m deep against 10.5 m) leaves footprint errors the roof search compensates for. A finer footprint step after the rebuild, and searching a U plan's two wings together, are the next things to try.

**Footprint search (available, off by default).** `AgentSettings.footprint_search` (`eval.run_eval --footprint-search`) refines the massing before the roof search: each footprint edge in or out, the whole plan wider or deeper, and the storey heights, at steps of 16%, 8% and 4%, scored by silhouette IoU with every roof flat; the roof search then starts from flat roofs. It does what it says on the massing (a T-plan wing drawn at 60% of its depth grows back, and silhouette IoU rose on all six quick-run buildings, e.g. t001 0.81 → 0.93), but it did not improve roofs. Offline, from the planner's massing of both quick runs (12 cases, test renderer against the Blender targets), roofs were all correct in 8 of 12 cases without it and 7 of 12 with it, both with flat roofs and with the planner's roofs put back after the moves. It fixed the T plan in both runs, but broke the L plan in one run and the rebuilt U plan in both (its wings come out asymmetric, and then get pitched roofs), and it renders about 2.5 times as many candidates (120–680 per building instead of 50–440). It stays off until that is solved; moving a U plan's wings as a mirrored pair is the obvious next step.

### Houses, townhouse rows and shopping malls (version 8)

![House, townhouse row, strip mall and plaza mall](docs/building_types.png)

*Rendered with the numpy stand-in renderer (`tests/mesh_runner.py`), not Blender. Run `python -m pba.smoke` to render them in Blender.*

New optional details give three more kinds of building. All of them are off by default, so every older spec gives the same mesh, vertex for vertex. Tests check this against hashes recorded before the change, for the four smoke examples, the five Blender fixtures and 30 sampled buildings.

| Field | Where | What the code builds |
|---|---|---|
| `porch` (depth, width fraction, posts) | `MassDetails` | a raised floor, posts and a low sloping roof in front of each door |
| `front_steps` (0–8) | `MassDetails` | a stoop of 0.17 m steps. The door is raised to its top |
| `bay_windows`, `bay_full_height` | `MassDetails` | angled bays, glazed on three sides, beside the door. The code picks the window columns clear of the door, porch and garage |
| `garage_door`, `door_position` (centre/left/right) | `MassDetails` | a wide garage door on the other side from the door |
| `units`, `party_walls` | `MassDetails` | the front split into equal units, each with its own door, steps, porch and bays, plus a strip between units. Party walls have no side windows |
| `sign_band`, `canopy`, `curtain_wall` | `FacadeSpec` | a fascia above the shop windows, a canopy over the ground floor, and a glazed front with mullions |
| `facade_side` (front/left/right) | `MassDetails` | turns a mass's facade to face −x or +x (a plaza wing facing its courtyard). The mass is built facing front, then turned a quarter |

The LLM only chooses these (types, counts, on/off). Sizes, heights and positions come from code (`geometry.front_plan`, `geometry.ground_front_levels`), and the validator uses the same functions to explain conflicts. For example: "only 1 window column(s) in each unit are clear of the door, garage and porch, so set bay_windows <= 1", or "the door stands 0.68 m up (steps or porch floor), so door_height must be at most 2.32 m". No new material roles: porches, steps, canopies and sign bands use `trim`, garage doors use `door`, and glazing uses `window`. So the raw-mesh format, and the towns project that reads it, are unchanged.

The four examples are in `pba/smoke.py` (`TYPE_EXAMPLES`):

| Example | Faces | Build time |
|---|---|---|
| house: porch, 2 steps, bay window, garage wing | 214 | 0.3 ms |
| townhouse row: 6 units, stoops, full-height bays, party walls | 1,032 | 1.5 ms |
| strip mall: 8 shops with canopy and sign band, glazed anchor store | 504 | 0.3 ms |
| plaza mall: U plan whose wings face the courtyard, glazed entrance | 1,170 | 1.0 ms |

For comparison, the 200 sampled buildings average 1,343 faces (maximum 4,356) and 0.8 ms each. That is unchanged from before.

**Agents.** The prompts now describe the new fields, and the detail planner's schema includes them. The benchmark targets do not use the new fields, so the numbers above still stand. The quick benchmark has not been re-run for this change: it needs Blender and an LLM key, and neither was available.

### Building-type samplers and type-aware search (version 9)

![Four random samples of each building type](docs/building_type_samples.png)

*Seeds 0–3 of each type, rendered with the numpy stand-in renderer.*

- **`building_type`** (`generic`, `house`, `townhouse`, `mall`) is a new massing field. It is a label only and changes no geometry. The massing planner is asked to set it.
- **Samplers** live in `pba/typologies.py` (`sample_typology(rng, kind)`, also reachable through `sample_spec(rng, kind)`):
  - `house`: 1–2 storeys, gable or hip roof. It sometimes has a garage or side wing, and may get a porch, steps, a bay window, a chimney, or dormers on a single storey.
  - `townhouse_row`: 3–8 units in one mass, with party walls, stoops, bays, dormers and chimneys.
  - `strip_mall`: 4–10 shops with a sign band and usually a canopy, and half the time an anchor store.
  - `plaza_mall`: a U of shop wings, with the side wings facing the courtyard, and usually a glazed entrance block.

  A random `sample_spec(rng)` still draws only from the six old layouts, so older seeds give the same buildings (tested by mesh hash). Validity on the first try, over 400 draws: house 89%, townhouse row 70%, strip mall 100%, plaza mall 100%. Rejected draws are redrawn.

  | Type | Mean faces (100 seeds) | Max faces |
  |---|---|---|
  | house | 194 | 334 |
  | townhouse row | 731 | 1,554 |
  | strip mall | 355 | 594 |
  | plaza mall | 841 | 1,218 |
- **Search.** Once the planner names a type, the feature search also tries that type's details:
  - houses and townhouses: porch, front steps and bay windows; a garage door on one-storey wings without a door; party walls for townhouses
  - malls: canopy, sign band and glazed front
  - townhouses and malls: one unit more or fewer, keeping each unit's windows

  The window-count search now steps by whole units. A `generic` building gets exactly the old candidates (tested), so the benchmark is searched as before.
- **Evaluation.** `param_report` adds `building_type_correct` and `type_feature_accuracy` (10 type features, `FEATURES_EXT`), which `eval.run_eval` reports in two new rows. `FEATURES` is unchanged. `python -m eval.make_targets --layouts house,townhouse_row,strip_mall,plaza_mall` makes a building-type benchmark.

**Window detector on the new types** (`python -m eval.check_type_windows 12`). This renders 12 samples of each type front-on with the stand-in renderer, with and without porches, steps, bays, garage doors, canopies, sign bands and glazed fronts:

| Type | Rows found equal to the plain version | Rows and counts per row equal | Rows = tallest storey count (plain) |
|---|---|---|---|
| house | 11/12 | 8/12 | 10/12 (11/12) |
| townhouse row | 12/12 | 7/12 | 12/12 (12/12) |
| strip mall | 12/12 | 6/12 | 12/12 (12/12) |
| plaza mall | 7/12 | 3/12 | 8/12 (10/12) |

Storeys are still counted on houses, townhouse rows and strip malls. Windows per row are not: bay windows add panels, and shop windows merge under a canopy. On plaza malls the glazed entrance block costs 2 of 12 storey counts. So the window-count search is less reliable on these types, and a benchmark of them (not yet run) should be read with that in mind.

**Limitations.** Masses are still rectangles, at most 60 × 40 m each and 100 m overall. That fits a neighbourhood shopping plaza but not a regional enclosed mall. Bay windows are on ground masses only, and only on the front of their mass. The window detector has not been tested on porches and canopies, which hide part of the ground floor.

### Textured materials and UVs (version 10, pba 0.4)

![A house, a townhouse row and a strip mall with finishes, Cycles](docs/materials_cycles.png)

*Typology seed 3 of each type in Cycles (64 samples): siding and shingle, brick and slate (old), stucco and membrane (new).*

- **`finish`** is a new optional field: `wall` (plain, brick, stone, stucco, siding, concrete, glass), `roof` (plain, tile, shingle, slate, metal, membrane) and `weathering` (new, lived_in, old). It is null by default, and then the build payload, the raw mesh and every render are exactly as before (tested on all `tests/data` fixtures).
- **UVs** come from one pure-Python function, `pba.geometry.face_uvs`, run after the build, so no builder changed. Each face is projected onto its own plane in metres: u along the face, v straight up a wall or up a roof slope. Brick courses therefore line up across walls and masses, and shingle rows run along the eaves. Tests check one UV per face corner, finite values within the building's extent, v = height on every wall, and that edge lengths are preserved.
- **Material descriptors** (`pba/materials.py`): with a finish, each raw-mesh material gets `pbr` = pattern, size in metres, roughness, metallic, an accent colour (mortar, gaps) and weathering. The palette colours stay the base colours. `pba.export.raw_mesh(spec)` writes `uvs` and `pbr` only when there is a finish.
- **Blender**: `blender/pbr_materials.py` builds procedural node trees for Eevee and Cycles (Brick Texture for brick, ashlar stone, tiles, shingles and slate; bands for siding and standing-seam metal; noise for stucco and concrete; grime at the base and streaks for weathering; a bump from the pattern). No image files. **Workbench still reads only the flat colour**, so every measurement render is unchanged: the `t004` fixture rendered front and three-quarter before and after this change differs by 0 pixels.
- **Agents**: the detail planner may name a finish from the photo (prompt and `DetailPlan.finish`). Search and critics ignore it, because their Workbench renders cannot see it. `pba.typologies.sample_finish(rng, building_type)` gives a plausible finish per type with its own rng, so typology seeds give the same buildings as before.
- **Cost**: geometry and face counts are unchanged. Exporting 50 random buildings takes 0.15 s flat and 0.49 s with UVs. Benchmarks were not re-run, because nothing the benchmark renders or measures changed.

**Limitations.** Projected UVs make each face start its pattern from world coordinates, so a pattern can be cut at a window panel's edge. Flat-roof tops are part of the wall boxes and stay plain in the shader. Glass is a flat glossy material with no mullions.

### Wing roofs on L, T and U plans (version 11)

The quick benchmark keeps finding the wrong roofs on wings: a hip or a gable instead of a mansard on t001 and t002, and two different roofs on the two wings of t003. This version adds an offline benchmark for this, finds the causes, and fixes two of them.

**Offline benchmark** (`python -m eval.wing_roofs --scenario visible`). It uses the 36 L, T and U buildings of `eval.make_targets` with seeds 0, 1 and 2 (seed 0 gives t001, t002, t003, ...). Targets are rendered with the numpy stand-in (`tests/mesh_runner.py`). The real `roof_search` node runs through the real MCP server, with no LLM. Each run starts from the true massing with every roof flat, then gets the errors the planner made in the quick runs:

- `noise`: widths and depths ±8%, and wall, roof and trim colours ±25 levels per channel.
- `visible`: as `noise`, with each wing drawn only where it stands in front of the main body (t001: 7.2 m instead of 14.1 m).
- `one_u`: U plans only. The main body is 2.5 m off-centre, one wing is drawn as in `visible` and the other is missing.

The score is the share of buildings with all roof types correct (as in `eval.run_eval`).

| Start massing | Before | After | Renders per building, before → after |
|---|---|---|---|
| True massing | 31/36 | 32/36 | 281 → 264 |
| Sizes and colours off (`noise`) | 25/36 | 28/36 | 281 → 276 |
| Wings drawn only in front of the main body (`visible`) | 25/36 (L 8, T 10, U 7) | 26/36 (L 10, T 8, U 8) | 280 → 273 |
| U plan with one wing missing (`one_u`) | 9/12 | 8/12 | 325 → 243 |

**Causes** (from runs of the old search with one error removed at a time):

1. **The two wings of a U plan were searched one after the other.** With slightly different sizes they often got different roofs. All 4 U failures in `noise` had one wing right and the other wrong. Even on the true massing, this happened in 3 U plans.
2. **Colours.** The roof score includes a colour term, so a palette that is a little off can flip the roof type. On t001 it turned a mansard into a gable. In `visible`, giving the true colours raises the score from 25 to 27 of 36.
3. **Short wings.** With the true wing depth (`noise`) and without it (`visible`), the old search gets the same 25 of 36. The hidden back half of a wing matters on some buildings and not on others.

**Changes:**

- **U wings are searched as a pair** (`AgentSettings.wing_pairs`, on). `search.wing_host` finds the body a wing projects from. `search.wing_twins` finds the wing mirrored across that body: same storeys, size and position within 20%. Every roof candidate and height step is applied to both wings, which also halves the wing renders.
- **Colours are measured from the target** (`AgentSettings.palette_fit`, on). The new MCP tool `fit_palette` (sandboxed: it renders, but writes nothing outside the workspace) renders the massing once more with each material's colour swapped. The pixels that change are exactly where that material shows. The median per-pixel difference to the target there gives a direction, and the step along it is chosen by rendering six steps and keeping the lowest `detail_error`. The renderer's lighting is not known exactly, so the step is searched rather than assumed. The tool runs before each roof sweep. Before the first sweep only walls can be measured, because flat-roof tops are wall-coloured; after it, roofs can be measured too. On t001 the roof colour moved from #776553 to #6d523c (true #6b4f3a), and the wing got its mansard back.
- **A wing's hidden back edge can be searched together with its roof** (`search.wing_depth_candidates`, `AgentSettings.wing_depth_search`, **off**). This tries the back edge at 0, 25, 50, 75 and 100% of the host's depth, scored in the union of the wing's and host's roof regions (`score_variants` now accepts a list for `roof_region_mass`). It is off because it did not help: with it, `visible` was 25/36 and `noise` 28/36, at 518–596 renders per building. It also moved correct wings on the true massing (t002: 14.7 m to 11.4 m), because the walls of the hidden part change nothing in the render.

For the agents, all of this happens in the roof search. No spec field, prompt or Blender script changed, and the planner still chooses the palette that the search starts from. Measurement renders stay flat-shaded Workbench.

**Quick benchmark with the LLM** (2026-12-12, pba 0.8, Blender 5.3.1 Workbench, `gpt-5.6-luna`, one run, 6 buildings), version 7 → this run: roof types 3/6 → **5/6**, mass count 100% → 100%, main-mass windows per floor 83% → 67%, feature accuracy 0.77 → 0.81, massing IoU 0.924 → 0.896, time per building 163 → 178 s (228 search renders on average, 331–350 on the L, T and U plans). The L plan t001 (mansard wing) and the U plan t003 (both wings) have their right roofs in a quick run for the first time. The one miss is again the T plan t002: the planner drew the wing 5.5 m deep against 14.7 m, and it got a gable instead of a mansard. The offline benchmark above was re-run with the same result, 26/36 in `visible`. One LLM run is a small sample; the planner's massing changes from run to run.

**Limitations.** Pairing has a cost: when the pair's roof is wrong, both wings are wrong. In `one_u` this happened once (s1t003: two gables instead of two hips, where the old search had found the hips). A T plan's wing that the planner draws too shallow is still not deepened by default, and the footprint search is still the only step that changes wing depth. The new test, `tests/test_wing_roofs.py`, covers t001 drawn as the planner draws it. The renderer used for testing (`tests/mesh_runner.py`) now computes face normals in one numpy call and broadcasts instead of using `meshgrid`. It produces the same pixels on every building tried and runs 2–3 times faster.

### Shaped footprints (version 12, pba 0.5)

![A rounded corner block with a round corner tower, an octagonal pavilion, a courtyard block, a domed rotunda and a chapel with a spire](docs/shaped_footprints.png)

*The five `pba.smoke.SHAPE_EXAMPLES`, drawn by the numpy test renderer (`tests/mesh_runner.py`, which matches Blender Workbench silhouettes at IoU >= 0.999 on the fixtures). They have not been rendered in Blender yet.*

Non-rectangular buildings come in four steps. Step 1 (pba 0.5) added footprints and their walls, windows and flat roofs. Step 2 (pba 0.6) adds hip roofs, domes and spires on them. Step 3 (pba 0.7) adds porticos, colonnades and more bay-window shapes. Step 4 (pba 0.8) adds samplers, an outline search and an offline benchmark.

- **`shape`** is a new optional field on each mass. `kind` is one of `rect`, `chamfered` (corners cut at 45 degrees), `rounded`, `polygon` (5 to 12 sides, one flat side facing the front), `circle` (24 facets) or `courtyard` (a ring of wings of equal width round an open court). It also has `corner` (cut or radius as a share of the shorter side) with `corners` = all, front or back, then `sides`, and `court`. **`width` and `depth` stay the size of the mass's box.** Every rectangle-based rule, the cameras, the roof regions, the search moves and the urban town layout therefore still hold, as conservative bounds. A null shape, or `kind = rect`, gives exactly the old payload and mesh. A test hashes the meshes and payloads of the 5 fixtures, 120 random layouts and 40 building-type samples, and all 165 are byte-identical to pba 0.4.
- **Geometry** (`pba/footprint.py`, standard library only, so it runs in Blender): outlines, edges with outward normals, a convex offset (for cornices, bands and parapets), and point-in-outline tests. `Geometry.extrude` builds a prism over a convex outline, optionally with a paired hole for a courtyard or a parapet ring, with faces wound explicitly. `build_shaped_mass` puts the door, shop windows, porch, steps, bays, balconies, canopy and sign band on the straight front edge, using the same code as a rectangle's front (`front_floor`, factored out of `build_mass`). Every other wall gets windows at the front's density, as many as fit. A circle gets `2 x windows_per_floor` windows spread evenly round it, symmetric about the front. Cornices, floor bands and parapets follow the outline and the court.
- **Validation**, with messages written for the LLM. Shaped masses take flat roofs in this version. A circle (or a polygon whose front side is under 2 m) has no straight front, so a door, storefront, porch or bays there are refused with "put them on another mass". On a circle, windows must fit its facets. A courtyard needs wings at least 2.5 m wide and a court at least 3 m each way. A mass standing on a shaped mass must lie inside its outline and off its court.
- **Mesh checks** (`tests/test_shapes.py`, 39 tests). Every part is closed and consistently wound with positive volume, which also holds for the non-convex rings. There are no zero-area faces or NaNs, the bbox stays within the box plus the cornice, UVs are finite, the same spec always gives the same mesh, outline areas match the analytic values, and offsets move every edge by the same distance.
- **Agents**: the schema the planners fill now includes `shape`, and the conventions prompt has one paragraph on it. Nothing else in the agents changed yet, so the search never proposes a shape. Shape-aware search and the benchmark come in step 4.
- **Raw meshes and urban**: the raw-mesh format is unchanged. A shaped building's faces are ordinary convex polygons, and urban's mesh check accepts them. Urban needs no code change. With pba 0.5 installed, its 229 tests pass and a default town still lays out in about 1 s, because urban does not use shapes yet.

| Building (20 x 20 m, 4 storeys, 5 windows per floor, cornice) | Faces | Windows | Build time |
|---|---|---|---|
| rect | 516 | 80 | 0.30 ms |
| chamfered | 724 | 112 | 0.61 ms |
| rounded | 988 | 144 | 0.84 ms |
| octagon | 1,012 | 160 | 0.84 ms |
| circle | 388 | 40 | 0.36 ms |
| courtyard | 736 | 112 | 0.61 ms |

The extra faces come from windows on the added walls, not from the curves: a rounded corner with 0.9 m windows gets one window per facet. 200 random rectangular buildings still build in 0.18 s (268,584 faces). `pba.stress` needs Blender and was not run.

**Roofs on shaped masses (step 2, pba 0.6).**

- **Hip on any convex outline** (`geometry.hip_faces`). Over a convex outline whose eaves all rise at the same pitch, the roof height at a point is proportional to its distance from the nearest eave line. So the face rising from eave i is the outline clipped by one half-plane per other eave: the straight skeleton, without an event queue. A regular polygon gives a pyramid, a chamfered block gives a hip with small corner facets, and a circle gives a 24-sided cone. Tests check that an octagon gives 8 triangles meeting at the centre, and that a 20 × 12 m rectangle gives the usual 8 m ridge.
- **Hip round a courtyard**: the ridge follows the middle of the ring of wings, with hips at the outer corners and valleys at the court's corners. This works because the wings are all equally wide.
- **`dome`** is a new roof type: 8 rings of the eave outline, scaled towards the centre along a `round` (quarter circle), `onion` (bulging up to 17% past the eaves, then a point) or `pointed` profile. `roof.profile` is new and optional, null means round, and it is dropped from the payload when null. **`spire`** is a new roof type: a straight cone or pyramid to a point. Both work on circles, polygons, chamfered and rounded shapes, and on rectangles. A dome on a rectangle must be roughly square (sides within 25%) and may rise at most 0.8 × the smaller side. `roof.height` keeps its 10 m limit, so a taller spire means a taller tower mass under it.
- **Validation**: gable and mansard roofs are refused on shaped masses, a dome or spire on a courtyard is refused ("it has an open middle"), dormers on shaped masses are refused for now, and `profile` is accepted only on domes.
- **Search**: `roof_type_candidates` also offers domes (at the current profile) and spires on shaped masses. Spires are tried up to 2 × the smaller side, capped at 10 m. Rectangles get exactly the candidates they got before (32 on a 14 × 10 m block, before and after). When the search moves a dome to another roof type, the profile is cleared.
- **Prompt**: one more paragraph on domes, spires and the roofs each shape can take. The LLM picks the type and profile, and the roof search finds the height.
- **Meshes**: every roof on every shape (11 shapes plus a rectangle, by 6 roofs, 72 cases) is closed, outward-facing, has no zero-area faces, and its top is exactly `roof.height` above the walls. On a 14 m octagon the roof is 9 faces for a hip or spire and 65 for a dome; on a circle it is 25 for a hip or spire and 193 for a dome. Building one of these masses takes 0.2–1.2 ms.

**Columns and bay windows (step 3, pba 0.7).**

![A town hall with a two-storey classical portico, shops behind a colonnade with box oriels above, a house with round bays and a flat-topped portico](docs/columns_and_bays.png)

*`pba.smoke.COLUMN_EXAMPLES`, drawn by the test renderer: front views above, three-quarter views below.*

- **`portico`** is a new optional detail: columns carrying an entablature in front of the door, under a pediment (a low gable facing the front, 0.22 × its width high) or a flat top. You choose `columns` (2–8), `style` (`square` piers, `round` 8-sided shafts, or `classical` 12-sided shafts on a base under a capital), `pediment`, `storeys` (1–4; 2 or more gives a giant order), `depth` and `width_fraction`. The code sizes the columns at a tenth of their height (0.35–1.0 m) and centres the portico on the door. `front_steps` become steps across the portico's full width.
- **`colonnade`** is a new optional detail: a covered walk 2.6 m deep along the whole ground-floor front, on columns about 3.2 m apart. Its value is the column style.
- **`bay_shape`** (`angled`, the default; `box`; or `round`, a half-octagon) and **`bay_start_floor`** are new: an oriel starts on an upper storey and stands on a stepped corbel. Oriels may sit above shop windows. Bay windows on the ground floor still may not.
- **Validation**: a portico needs a door and one unit, cannot go with a porch, cannot rise above the mass, and must fit the door and its columns ("use at most 5 columns or a wider portico"). A colonnade cannot go with a porch, portico, canopy, front steps or ground-floor bays, and needs a front at least 6 m long. Both need a straight front, so a circle refuses them.
- **Payload**: these keys are left out when unused, so the legacy hashes still match. The ground-floor-only bay logic now uses a range of storeys (`geometry.bay_rows`) instead of a count. It gives the same storeys as before for every old spec.
- **Search** (`type_toggles`, only once the planner names a building type, so generic buildings are searched as before): houses try a portico on or off and the other two bay shapes; malls try a square colonnade.
- **Prompt**: one more paragraph. The LLM chooses whether there is a portico, its style, columns and storeys, the colonnade and the bay shape. The code builds all the sizes.
- **Faces**: the town hall is 466 faces, the arcade street 750 and the bay house 205. A classical column is 38 faces (12-sided shaft, base and capital), a round one 10 and a square one 6.

**Agents and the offline benchmark (step 4, pba 0.8).**

- **Samplers** (`pba/shaped.py`, `SHAPED_LAYOUTS`): `rotunda`, `pavilion`, `courtyard`, `chamfered_block`, `corner_tower` and `chapel`. These include domes of all three profiles, spires, hips round polygons and courtyards, and porticos. `sample_spec(rng, kind)` and `eval.make_targets --layouts` accept them. They are kept apart from `LAYOUTS`, so every older seed and benchmark target is unchanged.
- **Outline search** (`search.shape_candidates`, the last step of `roof_search`, `AgentSettings.shape_search`, on). The planner names the kind. The search measures the corner size (0.1–0.4) and which corners (all or front), the number of sides (5, 6, 8 or 12) and the court (0.35–0.65). It scores massing silhouettes with the roofs just found, and needs a gain of 0.002 IoU. Masses without a shape get no candidates, so other buildings are searched exactly as before.
- **Kind search** (`shape_kind_search`, **off**): this also tries the neighbouring kinds (chamfered ↔ rounded, polygon ↔ circle, a plain rectangle).
- **Report**: `param_report` gains `shape_kinds_correct` and `shape_feature_accuracy`, over 7 features: a shaped footprint, dome, spire, portico, colonnade, bay shapes and oriels. `eval.run_eval` prints both. The older metrics are computed as before.
- **Prompt**: the planner is told to choose the kind from the three-quarter view, because a front view cannot tell a round or cut corner from a square one. The search then measures the proportions.
- `search.flat_roofs` now clears a dome's profile, which would otherwise make the flat-roofed spec invalid.

**Offline benchmark** (`python -m eval.shaped --scenario planner`). It uses 18 buildings, 3 of each shaped kind (seed 0), rendered front and three-quarter with the numpy stand-in. The real `roof_search` node runs through the real MCP server, with no LLM. Each run starts with every roof flat:

- `true`: the true massing.
- `planner`: the right kind with default proportions (corner 0.2 on all corners, 8 sides, court 0.5), sizes ±8% and colours ±25 levels.
- `swapped`: as `planner`, with the kind confused with its neighbour (chamfered ↔ rounded, polygon ↔ circle).

Scores count buildings, out of 18:

| Start | Search | Kinds right | Kinds and proportions right | Roof types right | Renders |
|---|---|---|---|---|---|
| true | outline search (default) | 18 | 17 | 15 | 154 |
| true | + kind search | 15 | 14 | 15 | 159 |
| planner | no outline search | 18 | 11 | 16 | 150 |
| planner | outline search (default) | 18 | 12 | 16 | 155 |
| planner | + kind search | 12 | 7 | 16 | 162 |
| swapped | outline search (default) | 3 | 1 | 12 | 162 |
| swapped | + kind search | 10 | 7 | 12 | 169 |

By kind, in `planner` with the default search: rotundas, chamfered blocks and courtyards come out with every kind and proportion right in 8 of 9; pavilions 2 of 3; corner towers 2 of 3; chapels 0 of 3.

**What this shows:**

1. **The first version made things worse, and was changed.** It searched outlines before the roofs, on flat-roofed silhouettes. The outline then bent to imitate the missing roof: a circle under a dome became a pentagon, and an octagon under a hip became a circle. On the true massing only 6 of 18 kept their proportions. Searching after the roof search, with the roofs in place, gives 17 of 18.
2. **The outline search gains little over the planner's defaults** (11 → 12 of 18). Corner sizes and courts are found, but **polygon sides are not**: a 6-sided and an 8-sided tower differ by a few pixels in both views, and the search picks 5 or 12 sides about as often as the truth. All 3 chapel towers fail this way.
3. **Kind search fixes confused kinds but breaks right ones.** It is off by default, because a planner that names the right kind loses more than a planner that confuses it gains. The planner's choice is the better signal, so the prompt asks it to look at the three-quarter view.
4. **Roof misses** in `planner` are 2 small towers: a chapel spire found as a hip, and a corner tower's dome found as a spire. A 6–9 m tower's roof covers few pixels. On the true massing, a rotunda's low cone was also found as a spire.

**LLM benchmark** (2026-12-12, one run, `gpt-5.6-luna`, Blender 5.3.1 Workbench). It uses 6 targets, one of each shaped kind (`python -m eval.make_targets --n 6 --layouts rotunda,pavilion,courtyard,chamfered_block,corner_tower,chapel --out eval/targets_shaped_blender`, then `eval.run_eval --targets eval/targets_shaped_blender`). These are the first Blender renders of the shaped buildings; the smoke examples above also render cleanly in Blender now.

| Metric | Result |
|---|---|
| Masses correct | 6/6 |
| Footprint kinds correct | 3/6 |
| Roof types correct | 5/6 |
| Shape feature accuracy (7 features) | 0.905 |
| Massing IoU, planner → final | 0.774 → 0.890 |
| Time per building | 144 s (173 search renders) |

- **The planner, not the search, misses the kinds.** It drew the courtyard block, the chamfered block and the chapel's 6-sided tower as plain rectangles. With no shape to start from, the outline search has nothing to measure, so these stay rectangles. The rotunda, the pavilion (polygon) and the corner tower were named right.
- **The one roof miss is the rotunda.** The planner gave its drum a dome and its entrance a mansard, where both are flat, and the search kept them. The offline benchmark starts every roof flat, so it does not test this.
- The offline benchmark was re-run with the same result: in `planner`, 18 kinds, 12 with proportions, 16 roofs, 155 renders.

**Limitations.** Domes and spires stand straight on the walls, with no drum, lantern or finial. The onion dome is faceted (8 rings). Columns have no entasis or fluting, and pediments have no cornice or moulding. A colonnade has no arches yet. Dormers are not built on shaped roofs, and gables do not intersect one another (a cross-shaped church roof is still two separate gables). Windows on angled and curved walls look narrow in the front view, so the window detector may count them differently; this is not measured yet. Ground masses are still checked for touching by their boxes, so a wing can touch a circle's box corner and leave a gap. Shaped masses cannot turn their facade (`facade_side`). The benchmarks were not re-run: nothing they generate or measure changed (the samplers and the search are the same), and the LLM benchmark needs an API key.

### Teaching the planner shaped footprints (version 13, pba 0.9)

![Three-quarter stand-in renders with the base coloured by measured wall direction](docs/wall_directions.png)

*The wall-direction measurement on stand-in renders (`python -m eval.outline_cues --figure docs/wall_directions.png`). Grey: walls square to the front. Orange: a straight wall at another angle (a cut corner or a polygon side). Blue: a curve. The L plan's base is all square.*

In the version 12 LLM run the planner drew the courtyard block, the chamfered block and the chapel's 6-sided tower as plain rectangles (3 of 6 kinds right). It already saw the three-quarter view, and the prompt already told it to read the shape there. Its notes show what went wrong. It called the chamfered block's side "a continuous facade" and added a separate wing to explain the window spacing that the cut corner changes. It called the hexagonal tower "a central square tower". Nothing downstream could recover: the critic prompt never mentioned outlines, and the outline search offered nothing to a rectangle. As with storeys and windows in version 2, the fix is a measurement rather than a longer prompt.

- **Measurement** (`measure.wall_directions`, MCP tool `wall_directions`, read-only). The lower edge of the silhouette in the three-quarter view is where the walls meet the ground. With the camera known (`camera.PERSPECTIVE_VIEWS`), the slope of that edge in each column gives the wall's direction on the ground: 0 degrees is parallel to the front, 90 is a side wall. A rectangle, and any L, T or U plan of rectangles, shows only 0 and 90. A stretch of wall at other angles is read as a **cut** (one straight wall: a chamfered corner or one side of a polygon), **facets** (several straight walls: a polygon) or a **curve** (the direction turns steadily). The angles also give the polygon side counts that fit: a wall at 45 degrees fits 8 sides, and one at 60 fits 6 or 12. Stretches narrower than 8% of the building are ignored, because these are the sides of steps, stoops and bay windows. It takes about 20 ms per image.
- **Agents.** The planner and the massing critic get the measurement as text, as they get the window rows. The conventions prompt now says what a rectangle, a cut corner, a polygon, a curve and a courtyard look like in the three-quarter view, and not to explain a cut corner with an extra wing. The planner's answer has a new `outline_check` field: one line per mass on the walls it sees at the corners, written before it chooses the shape. The critic may change shapes, and it is told when the target's measured walls are not square where the massing has a rectangle.
- **Search** (`search.cue_masses`, `search.cue_shapes`, part of the outline search). Each measured stretch is assigned to the ground mass in front of it, by projecting the footprints with the render camera. A mass the planner left as a rectangle is offered shapes only where a stretch falls on it: chamfered corners or the polygons that fit for a cut, rounded corners or a circle for a curve. Gable and mansard roofs become hips of the same height, because shaped masses cannot take them. If the mass takes a shape, its roof type is searched again, now with domes and spires, but not spires lower than 0.8 × the base, which look like hips. On masses already shaped, polygons are tried only with the side counts that fit. Where the measurement contradicts the planner's kind (a "circle" with straight walls, a "polygon" that curves), the neighbouring kinds are tried for that mass, as `shape_kind_search` does for every mass. Rectangular buildings show no stretches, so they are searched exactly as before (a test compares the renders and results). Switches: `AgentSettings.wall_cues` and `cue_shape_search`, both on.

**Measurement accuracy** (`python -m eval.outline_cues`). A building is flagged when the measurement finds any wall that is not square to the front:

| Images | Shaped (should be flagged) | Reading fits the kind | Rectangles and building types (should not be flagged) |
|---|---|---|---|
| Blender targets of the version 12 runs: 6 shaped, 24 quick benchmark | 5/5 | 5/5 | 0/24 |
| Stand-in renders, seed 0 (10 of each kind) | 50/50 | 50/50 | 0/100 |
| Stand-in renders, seed 1 (held out) | 50/50 | 49/50 | 0/100 |

The thresholds were set on seed 0 and the Blender targets, and seed 1 was then run unchanged. **Courtyards are not counted above, because this measurement cannot see them:** their outline is a rectangle (0 of 1 Blender and 0 of 20 stand-in courtyards flagged). For courtyards, only the prompt has changed.

**Offline benchmark** (`python -m eval.shaped`, the 18 buildings of version 12, no LLM). The new scenario `rect` is the version 12 LLM failure: every shaped mass drawn as a plain rectangle in its box, with the same size and colour noise as `planner`. Scores are buildings out of 18:

| Start | Version | Kinds right | Kinds and proportions right | Roof types right | Renders |
|---|---|---|---|---|---|
| true | 12 | 18 | 17 | 15 | 154 |
| true | 13 | 18 | 17 | 15 | 153 |
| planner | 12 | 18 | 12 | 16 | 155 |
| planner | 13 | 18 | **16** | 16 | 154 |
| swapped | 12 | 3 | 1 | 12 | 162 |
| swapped | 13 | **9** | **7** | 12 | 167 |
| rect | 12 (`--off cue_shape_search`) | 0 | 0 | 9 | 177 |
| rect | 13 | **13** | **11** | **14** | 199 |

- **From rectangles**, 13 of the 15 buildings whose shape shows at the base get the right kind: every rotunda, pavilion, chamfered block and chapel. Courtyards (3) cannot be seen. Two corner towers stay wrong. One stands at the left corner, where its angled walls face away from the camera. The other is a circle found as a square with large rounded front corners. Roofs improve from 9 to 14, because a tower that becomes a polygon can then be given its spire or dome.
- **Polygon sides are now found** (`planner` 12 → 16 with proportions right). Version 12 picked 5 or 12 sides about as often as the truth, because a 6-sided and an 8-sided tower differ by a few pixels in a silhouette. The measured angles leave one or two side counts to try. All 3 pavilions and 2 of 3 chapel towers now have the right number of sides.
- **Confused kinds are partly fixed** (`swapped` 3 → 9 kinds). This is about as many as the ungated kind search fixed in version 12 (10), but here it does not break right kinds: `true` and `planner` keep all 18.
- A first version searched the roof again after a new outline with every roof type. It found low "spires" (a 3–5 m cone on a 14–22 m base, which looks like a hip) on 3 buildings whose roofs were hips (roofs 11 of 18). Only spires at least 0.8 × the base are now tried there.

**Rectangular buildings are unchanged.** The wing-roof benchmark (`python -m eval.wing_roofs --scenario visible`, 36 L, T and U plans) gives 26 of 36 roof sets, L 10, T 8 and U 8, with 273 renders on average, the same as version 11. None of its buildings shows an angled wall, so no shape is offered.

**LLM benchmark** (2026-12-13, `gpt-5.6-luna`, Blender 5.3.1 Workbench, one run per version). These are the same 6 shaped Blender targets and the 6-building quick run as in version 12. "13a" is the code above as first merged. "13b" adds three fixes found by reading the 13a run:

| | 12 | 13a | 13b |
|---|---|---|---|
| Shaped: footprint kinds correct | 3/6 | 1/6 | **4/6** |
| Shaped: roof types correct | 5/6 | 4/6 | 4/6 |
| Shaped: shape feature accuracy (7 features) | 0.905 | 0.929 | 0.952 |
| Shaped: massing IoU after the critic | 0.890 | 0.848 | 0.833 |
| Quick: footprint kinds correct (all rectangles) | 6/6 | 6/6 | 6/6 |
| Quick: roof types correct | 5/6 | 4/6 | **6/6** |
| Quick: massing IoU after the critic | 0.896 | 0.928 | 0.920 |

- **13a made things worse, and the planner's notes show why.** The planner used the measurement: it named the chamfered block's cut corner for the first time. But the massing critic rounded two rectangles the planner had drawn correctly, the rotunda's entrance block and the corner tower's hall. On the corner tower it was following a false "curve" at -12 degrees where the round tower meets the hall. The planner also called the pavilion and the chapel tower chamfered, because the text read a single angled wall as "a cut corner (a polygon fits too)".
- **The 13b fixes:** (1) short stretches pointing outside 0–90 degrees are dropped, because they are junctions between masses, not walls. (2) On a roughly square mass, a single angled wall is described as a polygon side, and the outline search may turn a roughly square chamfered mass into the polygon that fits. (3) The critic may not change a footprint kind against the measurement. A code guard (`nodes._keep_measured_kinds`) undoes such a change, and it did so once, on the corner tower's hall. Offline, the four `eval.shaped` scenarios give exactly the numbers in the table above, before and after these fixes.
- **In 13b, the planner names the rotunda, the pavilion (8 sides), the chapel tower (6 sides) and the corner tower right**, and every mass in the quick run is a rectangle. Two kinds are still wrong. The courtyard block is drawn as a rectangle, as in version 12, and nothing measures courts. Fix (2) now pulls the other way on the chamfered block (21 × 19 m, so roughly square), which became an octagon. The rule cannot tell a large chamfer on a squarish block from an octagon. Two roofs are wrong: the rotunda's entrance block got a mansard, and the corner tower got a mansard hall and a hip on the tower.
- **One run per version is a small sample.** The planner changes from run to run, and a one-building change is within that noise. The quick run's roofs (4/6 → 6/6) did not depend on any change aimed at them.

**Limitations.** The measurement reads the base of the three-quarter view only. It does not see masses standing on another mass's roof, angled walls on the left of a building (they face away from the camera), or courtyards. It assumes the render camera, so on a photograph from another angle the directions are wrong. A real photo would need the camera estimated first, and its shadows and textures would make the silhouette edge noisier. Rounded corners and circles both read as curves, and the outline search tells them apart by silhouette, which fails on one corner tower.

## Quick start

Requires Python 3.10+, Blender 4.x and an OpenAI API key for a vision-capable model.

```bash
git clone <this repo> && cd agentic-procedural-buildings
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add OPENAI_API_KEY and PBA_MODEL; set BLENDER_PATH if blender is not on PATH

pytest -q                   # 114 tests; no Blender or API key needed
python -m pba.smoke         # renders four example buildings into workspace/runs/
```

Build from a description:

```bash
python -m pba.cli --prompt "a U-shaped civic building with a mansard roof, dormers and a cornice"
```

Reconstruct a target image:

```bash
python -m eval.make_targets --n 24 --seed 0          # synthetic benchmark with ground truth
python -m pba.cli --target-front eval/targets/t004_front.png \
                  --target-three-quarter eval/targets/t004_three_quarter.png
```

Run the benchmark:

```bash
python -m eval.run_eval --out eval/results           # add --limit 6 for a quick check, --no-search to ablate
```

`eval/results/summary.md` holds the metrics overall and per layout; `eval/results/sessions/` keeps a full log of every run (specs, renders, overlays, measurements, critic notes).

### Use the MCP server from any MCP client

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
| `get_building_schema` | read-only | JSON schema of a building spec |
| `validate_building` | read-only | Check a spec; errors are written for an LLM to fix |
| `render_building` | sandboxed | Build and render in Blender (optionally massing only) |
| `compare_to_target` | read-only | Silhouette IoU, SSIM, combined score |
| `diagnose_difference` | sandboxed | Overlay image and where the silhouettes differ |
| `count_windows` | read-only | Window rows, columns and spacing in a front view |
| `wall_directions` | read-only | Directions of the walls along the base in the three-quarter view (cut corners, polygons, curves) |
| `score_variants` | sandboxed | Render and score up to 40 candidates in one Blender process |
| `export_blend` | destructive | Save a `.blend` (the agent asks a human first) |

## Project layout

```
pba/spec.py            building specification (Pydantic), validation, sampler, evaluation report
pba/mcp_server.py      MCP server exposing Blender
pba/measure.py         window detection, silhouette diagnosis, detail error, wall directions
pba/metrics.py         IoU + SSIM
pba/geometry.py        building geometry in plain Python: one merged mesh per building, no Blender needed
pba/footprint.py       footprint outlines for shaped masses (chamfered, rounded, polygon, circle, courtyard)
pba/blender_runner.py  headless Blender runner (single, batch, and multi-building scenes)
pba/stress.py          district-scale stress test: many placed buildings in one scene
pba/agent/             LangGraph graph, agent nodes, prompts, search candidates, MCP client, LLM adapter
blender/               mesh writing and rendering script (runs inside Blender)
eval/                  benchmark generation and evaluation
tests/                 518 tests: geometry, fake renderer, real-mesh stand-in renderer, scripted LLM,
                       real Blender fixtures
```

## Design notes

- **MCP as the boundary.** The agents never import Blender code. The same tools serve LangGraph, a desktop assistant or an IDE agent, and a Blender crash cannot take down the agent.
- **Guardrails.** Two-level validation (field ranges, then structural rules such as "a tower must stand inside a flat-roofed mass") with errors fed back for self-repair. File access is confined to a workspace, export names are sanitised, and a human approves the only destructive tool.
- **Best so far, not last.** Each stage keeps its best-scoring iteration, so a bad edit cannot make the result worse.
- **Scale-free evaluation.** Renders are framed to fit the building, so absolute size cannot be recovered from one image. Metrics compare counts, types and proportions.

## Scenes of many buildings

The building geometry is plain Python (`pba/geometry.py`): one merged mesh per building, verified identical to the earlier Blender-side builder on 304 buildings. Buildings carry a `Placement` (position and rotation), identical buildings share one mesh, and `render_scene` renders many placed buildings in one Blender scene with aerial and top-down views.

```bash
python -m pba.stress --n 200 --distinct 20     # 200 buildings, 20 designs: build and render times
```

This is the foundation of the companion project [agentic-procedural-urban](https://github.com/ihossain-cu/agentic-procedural-urban), which combines these buildings with plants from [agentic-procedural-plants](https://github.com/ihossain-cu/agentic-procedural-plants) into generated towns. Install this package with `pip install -e .` to use it from there.

## Limitations and next steps

- Shaped footprints: in one LLM run, 4 of 6 footprint kinds are right (version 12: 3 of 6). Courtyards cannot be measured, because their outline is a rectangle, so they depend on the planner seeing the court. A large chamfer on a squarish block and an octagon read the same.
- U plans with identical wings; roof types (59%) and windows per floor (59%) remain the weakest metrics. Version 11 pairs the U wings and measures colours (offline: 25 → 26–28 of 36 roof sets correct from planner-style massings); the LLM benchmark has not been re-run since.
- When a critic or the detail planner cannot produce a valid spec after 3 repairs, the run now keeps the last valid spec (the best massing, or the fixed massing with blank details for the render-and-test feature search to fill in) and carries on; `--no-fallback` restores the old behaviour. The massing planner has no earlier spec, so a failure there still stops the run. The results table above predates this change and has not been re-run.
- Synthetic targets only. Real facade photos would need segmentation for the silhouette.
- Planned: critics as separate services speaking the Agent2Agent (A2A) protocol; tracing (LangSmith or Langfuse); emitting Blender Geometry Nodes graphs; Docker image.
