from __future__ import annotations

import json

from pydantic import BaseModel, Field

from typing import Optional

from ..spec import Finish, MassDetails, MassingFields

CONVENTIONS = """\
You control a procedural building generator. A building is a set of rectangular MASSES (wings,
podiums, towers, setback tiers), listed in order; mass 0 is the main body.

Coordinates (metres): x runs left to right along the front, y runs away from the viewer (front
facades face -y; negative y is closer to the viewer), z is up. A mass's (x, y) is its footprint
centre; width is its size in x, depth its size in y.
- Ground masses (on_top_of = null) stand on the ground and must touch or overlap an earlier ground mass.
  A wing that projects towards the viewer has a more negative y than the main body.
- A mass with on_top_of = k stands on the roof of mass k: a setback tier or a tower. Its footprint
  must lie within mass k's footprint, and mass k must have a flat roof.
- Storeys: the first storey of a ground mass is ground_floor_height; every other storey is floor_height.
- Roofs: flat (with parapet_height), gable (ridge_axis x = ridge parallel to the front so the front
  shows a sloping roof; y = the triangular gable end faces the front), hip, or mansard (steep sides,
  flat top). height is the rise above the walls (>= 0.5 for every roof but flat).
- shape (null = rectangle) is the outline inside the width x depth box, which stays the size of the box:
  chamfered or rounded corners (corner = cut or radius as a fraction of the shorter side; corners all,
  front or back), polygon (sides; a flat side faces the front: octagonal towers, hexagonal pavilions),
  circle (rotunda, round corner tower), courtyard (wings round an open court; court = its share of the
  shorter side). A circle has no straight front, so its door and shop windows go on another mass.
  Choose the kind from what the image shows; a search then measures the corner size, sides and court.
  A front view cannot tell a round or cut corner from a square one, so read the shape in the three-quarter
  view, where a rectangle shows exactly two walls at each visible corner (the front and the right side)
  meeting at one vertical edge. A third, narrower wall between them is a cut (chamfered) corner. Several
  narrow walls turning in steps are a polygon (a tower showing three faces is a hexagon or octagon, not a
  square). A base that curves with shading that changes gradually is a circle or a rounded corner. A
  courtyard's outline is a rectangle, but its roof shows a band of wall (the court's far side) with roof
  behind it. Do not explain a cut corner or a curve with an extra wing: it changes the window spacing
  too. When "measured wall directions" are given, trust them over your impression: walls at angles other
  than 0 and 90 degrees cannot belong to a rectangle.
- More roofs: dome (profile round, onion or pointed) and spire (a tall cone or pyramid, e.g. on a church
  or corner tower), for circles, polygons, rounded or chamfered shapes, or a roughly square rectangle.
  Shaped masses take flat, hip, dome or spire roofs (no gable or mansard); a hip on a regular polygon is
  a pyramid, and a courtyard takes flat or hip (running round the court). The code finds exact heights.

Details, one entry per mass in the same order:
- facade: windows_per_floor across the front and back of every storey (sides get a proportional
  number), window size and sill; storefront = large shop windows on the ground floor (ground masses
  only); cornice = projecting band at the top of the walls; floor_bands = thin bands between storeys;
  pilasters = vertical strips between window bays.
- has_door: an entrance centred on that mass's front (ground masses only; usually the mass that
  sits furthest forward). has_balconies: a balcony under every front window from the second storey up.
- dormers (gable/hip/mansard roofs), chimneys, rooftop_units (flat roofs with nothing on top).
- building_type (chosen with the massing): house, townhouse (a terraced row), mall (strip mall or
  shopping plaza) or generic for anything else. It changes no geometry, but it lets the search try that
  type's details below, so set it whenever the building clearly is one of these.
- Building types (all optional; leave them at their defaults when the image does not show them):
  houses: porch (covered, on posts, in front of the door), front_steps (a stoop up to a raised door),
  bay_windows (angled bays beside the door; bay_full_height for every storey), garage_door, and
  door_position left/right. Townhouse rows: ONE mass with units = number of houses, each unit with its
  own door, steps, porch and bays; party_walls = no side windows. Malls and shopping plazas: storefront
  with units = number of shops, sign_band (fascia above the shop windows), canopy, curtain_wall (glazed
  front, e.g. the entrance block). facade_side left/right turns a mass's facade to face -x/+x, as on the
  wings of a U-shaped plaza that face their courtyard; its windows_per_floor then run along its depth.
  The code sizes porches, steps, bays, canopies and sign bands; you only choose them.
- Columns and bay shapes (optional): portico = columns carrying an entablature in front of the door,
  with a pediment (triangular gable) or a flat top; choose columns, style (square, round, classical) and
  storeys (2+ for columns rising through several storeys, as on a civic front). colonnade = a covered walk
  on columns along the whole ground-floor front (arcaded shops). bay_shape angled, box or round;
  bay_start_floor >= 1 makes the bays oriels that start on an upper storey (they can sit above shops).
Rules: windows_per_floor x window_width <= 0.85 x the facade length (the mass width, or its depth for
facade_side left/right); windows_per_floor must be a multiple of units; window_sill_height + window_height <=
floor_height - 0.25; door_height <= ground_floor_height - 0.2.

Views: 'front' is an orthographic, straight-on view of the front. 'three_quarter' is a perspective view
from the front-right, slightly above. Images are framed to fit the building, so absolute size is not
visible: infer metres from proportions, assuming storeys of about 3 m.
"""

MASSING_PLANNER_SYSTEM = CONVENTIONS + """
You are the MASSING agent. Decide the building's overall form: how many masses, their footprints,
storey counts, stacking and roof shapes, plus storey heights and the colour palette. Facade and roof
details are decided later by another agent, so ignore windows, doors and ornaments for now.
Work from the silhouette: count distinct volumes, compare their heights in storeys, and identify
each roof type. Name the building_type: a townhouse row is ONE mass (its houses become units later), a
strip mall is usually one long low mass (plus an anchor store), a shopping plaza a U of low wings."""

MASSING_CRITIC_SYSTEM = CONVENTIONS + """
You are the MASSING critic. You see the goal and a render of the current massing with all details
switched off. When there is a target image you also get a silhouette overlay (red = target only,
blue = your building only) with measured differences per vertical strip, and window rows detected on
the target (each mass's storeys = its number of window rows). Use them: find which mass causes each red
or blue area and fix its size, position, storeys or roof. Fix the form only:
missing or extra masses, footprint proportions and positions, footprint shapes (shape.kind: compare the
measured wall directions of the target and your render), storey counts, stacking and roof types.
Change only what you have evidence for: change a mass's shape kind only where the measured wall directions
put angled or curved walls on it (or none on a shaped mass); a mass the planner drew as a rectangle next to a
round tower stays a rectangle. If the massing already matches, set matches_goal to true and
return the building unchanged."""

DETAIL_PLANNER_SYSTEM = CONVENTIONS + """
You are the DETAIL agent. The massing is fixed and must not change. For each mass, in order, choose
the facade (windows per floor and window size, storefront, cornice, floor bands, pilasters), door,
balconies and roof details (dormers, chimneys, rooftop units). Count windows per storey carefully on
each visible facade.
Also name the surface finish when the image shows it: wall (plain, brick, stone, stucco, siding =
horizontal boards, concrete, glass = a glazed office facade), roof covering (plain, tile, shingle,
slate, metal, membrane) and weathering (new, lived_in, old). Keep the palette colours: they are the
base colours of these materials. The finish only affects textured renders, never the measured
images, so leave finish null when unsure."""

DETAIL_CRITIC_SYSTEM = CONVENTIONS + """
You are the DETAIL critic. The massing is fixed. When there is a target image you get automatic window
detection for both the target and your render; make your rows match the target's row by row (windows
per row, wide shop windows on the ground row, small dormer windows at the top). Then fix the other
details of each mass: window count and size, storefront, cornice, floor bands, pilasters, door,
balconies, dormers, chimneys, rooftop units. Name the most visible differences first and change only
what you have evidence for. If the details already match, set matches_goal to true and return them
unchanged."""


class MassingPlan(BaseModel):
    rationale: str = Field(description="Brief reasoning: the volumes you see or infer, their storeys and roofs.")
    outline_check: list[str] = Field(default_factory=list, description=(
        "One line per mass, in order, written BEFORE choosing its shape: the walls you see at its visible "
        "corners in the three-quarter view (two square walls, a third cut face, several faces, a curve, a "
        "band of wall inside the roof), whether the measured wall directions agree, and the shape kind chosen."))
    building: MassingFields


class MassingCritique(BaseModel):
    assessment: str = Field(description="One or two sentences on how close the massing is to the goal.")
    issues: list[str] = Field(description="Differences in form, most important first. Empty if it matches.")
    matches_goal: bool
    building: MassingFields = Field(description="The revised massing (unchanged if matches_goal).")


class DetailPlan(BaseModel):
    rationale: str = Field(description="Brief reasoning about each mass's facade and roof details.")
    details: list[MassDetails] = Field(description="Exactly one entry per mass, in mass order.")
    finish: Optional[Finish] = Field(None, description="Wall and roof materials seen in the image; null if unsure.")


class DetailCritique(BaseModel):
    assessment: str = Field(description="One or two sentences on how close the details are to the goal.")
    issues: list[str] = Field(description="Detail differences, most important first. Empty if it matches.")
    matches_goal: bool
    details: list[MassDetails] = Field(description="The revised details, one per mass (unchanged if matches_goal).")


def to_json(obj) -> str:
    return json.dumps(obj, indent=2)


def history_summary(history: list[dict], stage: str) -> str:
    rows = [h for h in history if h["stage"] == stage]
    if not rows:
        return "none"
    out = []
    for h in rows:
        score = "n/a" if h.get("score") is None else f"{h['score']:.3f}"
        out.append(f"iteration {h['iteration']}: score {score}; changed {h.get('changed') or 'initial'}")
    return "\n".join(out)
