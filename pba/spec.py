"""Parametric building specification: the "procedural program" the agents edit.

A building is a set of rectangular *masses* (wings, podiums, towers, setback
tiers). Each mass has a layout (footprint, storeys, roof) and details (window
grid, storefront, cornice, floor bands, pilasters, balconies, dormers,
chimneys, rooftop units). The split mirrors the two agent stages:

    MassingFields       global heights, colours and the list of mass layouts
    BuildingSpecFields  MassingFields + one MassDetails per mass
    BuildingSpec        BuildingSpecFields + cross-field validation

Coordinates: x runs left to right along the front of the building, y runs away
from the viewer (front facades face -y), z is up. A mass's (x, y) is the centre
of its footprint. A mass with on_top_of = k sits on the roof of mass k.

Validation errors are written for the LLM: they say what is wrong and how to fix it.
"""

from __future__ import annotations

import math
import random
import re
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from . import footprint as fp
from .geometry import STEP_RISE, front_plan, ground_front_levels

HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")
TOL = 0.05


class RoofType(str, Enum):
    flat = "flat"
    gable = "gable"
    hip = "hip"
    mansard = "mansard"
    dome = "dome"
    spire = "spire"


class Axis(str, Enum):
    x = "x"
    y = "y"


PITCHED = (RoofType.gable, RoofType.hip, RoofType.mansard)
CENTRED = (RoofType.dome, RoofType.spire)          # rise to one central point (version 12)


# --------------------------------------------------------------------------- models
class RoofSpec(BaseModel):
    type: RoofType = RoofType.flat
    height: float = Field(0.0, ge=0.0, le=10.0, description="Rise above the walls (gable, hip, mansard).")
    ridge_axis: Axis = Field(Axis.x, description="Gable only: x = ridge parallel to the front, y = gable end faces the front.")
    parapet_height: float = Field(0.6, ge=0.0, le=1.5, description="Flat roofs only.")
    profile: Optional[Literal["round", "onion", "pointed"]] = Field(
        None, description="Dome only: round (hemispherical), onion (bulging, with a point) or pointed; null = round.")


class ShapeSpec(BaseModel):
    """The outline that fills a mass's width x depth box. Width and depth stay the size of that box, so
    a round tower 10 m across has width = depth = 10. The code builds the curves and corners."""
    kind: Literal["rect", "chamfered", "rounded", "polygon", "circle", "courtyard"] = Field(
        "rect", description="rect = plain box; chamfered = corners cut at 45 degrees; rounded = rounded corners; "
                            "polygon = regular polygon (octagonal tower, hexagonal pavilion); circle = round "
                            "(rotunda, round tower); courtyard = a ring of wings round an open court.")
    corner: float = Field(0.2, ge=0.05, le=0.45, description="chamfered / rounded: size of the cut or radius, "
                                                             "as a fraction of the shorter side.")
    corners: Literal["all", "front", "back"] = Field("all", description="chamfered / rounded: which corners.")
    sides: int = Field(8, ge=5, le=12, description="polygon: number of sides, one of them flat to the front.")
    court: float = Field(0.5, ge=0.3, le=0.7, description="courtyard: the court's share of the shorter side; "
                                                          "the wings round it all get the same width.")


class MassLayout(BaseModel):
    name: str = Field("main", max_length=40, description="Short label, e.g. 'main', 'east wing', 'tower'.")
    x: float = Field(0.0, ge=-60, le=60, description="Footprint centre, left/right (m).")
    y: float = Field(0.0, ge=-60, le=60, description="Footprint centre, front/back (m); negative is towards the viewer.")
    width: float = Field(12.0, ge=4.0, le=60.0, description="Size along x (m).")
    depth: float = Field(10.0, ge=4.0, le=40.0, description="Size along y (m).")
    num_floors: int = Field(3, ge=1, le=30)
    on_top_of: Optional[int] = Field(None, ge=0, description="Index of the mass this one stands on (setback tier or tower); null for ground masses.")
    roof: RoofSpec = Field(default_factory=RoofSpec)
    shape: Optional[ShapeSpec] = Field(None, description="Footprint outline inside the width x depth box; "
                                                         "null = a plain rectangle.")

    def is_shaped(self) -> bool:
        return self.shape is not None and self.shape.kind != "rect"

    def outline(self) -> list[tuple[float, float]]:
        """The footprint outline, counter-clockwise seen from above (a rectangle unless shaped)."""
        return fp.outline(self.shape.model_dump() if self.shape else None, self.x, self.y, self.width, self.depth)

    def court(self) -> list[tuple[float, float]] | None:
        return fp.court_outline(self.shape.model_dump() if self.shape else None, self.x, self.y, self.width, self.depth)

    def front_run(self) -> tuple[float, float] | None:
        """(x0, x1) of the straight front wall, or None when there is none (a circle)."""
        pts = self.outline()
        k = fp.front_edge(pts)
        if k is None:
            return None
        a, b = pts[k][0], pts[(k + 1) % len(pts)][0]
        if b - a < 2.0 or (self.shape is not None and self.shape.kind == "circle"):
            return None
        return (a, b)


class FacadeSpec(BaseModel):
    windows_per_floor: int = Field(4, ge=0, le=24, description="Windows across the front and back on each floor; sides get a proportional count.")
    window_width: float = Field(1.2, ge=0.4, le=3.0)
    window_height: float = Field(1.5, ge=0.5, le=3.0)
    window_sill_height: float = Field(0.9, ge=0.2, le=1.5)
    storefront: bool = Field(False, description="Ground masses only: large shop windows across the front ground floor.")
    cornice: bool = Field(False, description="Projecting band at the top of the walls.")
    floor_bands: bool = Field(False, description="Thin horizontal bands between storeys.")
    pilasters: bool = Field(False, description="Vertical strips between window bays on the front and back.")
    sign_band: bool = Field(False, description="Shops and malls: a solid fascia for signs above the shop windows (needs storefront).")
    canopy: bool = Field(False, description="Shops and malls: a flat canopy projecting over the ground-floor front (ground masses only).")
    curtain_wall: bool = Field(False, description="Fully glazed front above the ground floor (and on the ground floor too unless "
                                                  "storefront), as on a mall entrance or office block. Replaces the front windows.")


class PorchSpec(BaseModel):
    """A covered porch in front of the door (or of each unit's door), on posts, with a low roof."""
    depth: float = Field(2.4, ge=1.2, le=4.0, description="How far the porch projects from the front wall (m).")
    width_fraction: float = Field(0.6, ge=0.25, le=1.0, description="Share of the front (of each unit) it spans, centred on the door.")
    posts: int = Field(2, ge=2, le=8, description="Posts along the porch's front edge.")


class PorticoSpec(BaseModel):
    """A columned porch in front of the door, with an entablature and usually a pediment (classical
    fronts, civic buildings, plantation houses). The code sizes the columns."""
    columns: int = Field(4, ge=2, le=8, description="Columns across the front of the portico.")
    style: Literal["square", "round", "classical"] = Field("round", description="square piers, plain round columns, "
                                                                                 "or classical (base and capital).")
    pediment: bool = Field(True, description="Triangular gable on top; false = a flat top.")
    storeys: int = Field(1, ge=1, le=4, description="Storeys the columns rise through (2+ = a giant order).")
    depth: float = Field(3.0, ge=1.5, le=5.0, description="How far it projects from the front wall (m).")
    width_fraction: float = Field(0.5, ge=0.25, le=1.0, description="Share of the front it spans, centred on the door.")


class MassDetails(BaseModel):
    facade: FacadeSpec = Field(default_factory=FacadeSpec)
    has_door: bool = Field(False, description="Door centred on this mass's front facade (ground masses only).")
    door_width: float = Field(1.6, ge=0.8, le=4.0)
    door_height: float = Field(2.6, ge=2.0, le=4.5)
    has_balconies: bool = Field(False, description="Balcony under each front window from the second storey up.")
    balcony_depth: float = Field(1.0, ge=0.5, le=2.0)
    dormers: int = Field(0, ge=0, le=8, description="Gable, hip or mansard roofs only.")
    chimneys: int = Field(0, ge=0, le=4)
    rooftop_units: int = Field(0, ge=0, le=6, description="Mechanical boxes; flat roofs only.")
    units: int = Field(1, ge=1, le=12, description="Equal side-by-side units along the front (townhouses in a row, shops in a "
                                                    "mall), each with its own door, steps, porch and bay windows.")
    party_walls: bool = Field(False, description="No windows on the side walls, because neighbours are built against them (terraces).")
    door_position: Literal["centre", "left", "right"] = Field("centre", description="Where the door sits in the front of each unit.")
    front_steps: int = Field(0, ge=0, le=8, description="Steps up to a raised ground floor in front of each door (a stoop); "
                                                         f"each step rises {STEP_RISE} m.")
    porch: Optional[PorchSpec] = Field(None, description="Covered porch in front of each door (ground masses only); null for none.")
    bay_windows: int = Field(0, ge=0, le=4, description="Angled bay windows projecting from the front of each unit, beside the door.")
    bay_full_height: bool = Field(False, description="Bay windows rise through every storey instead of the ground floor only.")
    bay_shape: Optional[Literal["angled", "box", "round"]] = Field(
        None, description="Bay windows: angled (45-degree sides), box (square) or round; null = angled.")
    bay_start_floor: Optional[int] = Field(None, ge=1, le=29, description="Oriel: the storey (0 = ground) the bay windows "
                                                                          "start on, standing on a corbel; null = the ground floor.")
    portico: Optional[PorticoSpec] = Field(None, description="Columned porch with entablature and pediment in front of the "
                                                             "door (ground masses with one unit); null for none.")
    colonnade: Optional[Literal["square", "round", "classical"]] = Field(
        None, description="A covered walk on columns of this style along the whole ground-floor front; null for none.")
    garage_door: bool = Field(False, description="A wide garage door on the ground floor of each unit (beside the door if there is one).")
    facade_side: Literal["front", "left", "right"] = Field(
        "front", description="Which way this mass's facade (door, shop windows, porch, bays, the windows_per_floor side) faces: "
                             "front = towards the viewer (-y); left / right = towards -x / +x, e.g. the wings of a U-shaped "
                             "shopping plaza facing their courtyard. The facade then runs along the mass's depth.")


class Palette(BaseModel):
    wall: str = "#d9cbb0"
    window: str = "#2e3b4e"
    roof: str = "#6b4f3a"
    door: str = "#5a3825"
    trim: str = Field("#f2efe6", description="Cornices, bands, pilasters, rooftop units.")

    @field_validator("wall", "window", "roof", "door", "trim")
    @classmethod
    def _hex(cls, v: str) -> str:
        if not HEX_COLOR.match(v):
            raise ValueError(f"colour must look like #RRGGBB, got {v!r}")
        return v.lower()


class Finish(BaseModel):
    """What the surfaces are made of, for Eevee and Cycles renders (Workbench, the measurements and the
    previews keep the flat palette colours). The palette colours stay the base colours: brick walls in a
    red palette are red brick. Choose from what the image shows; the sizes and shading come from code."""
    wall: Literal["plain", "brick", "stone", "stucco", "siding", "concrete", "glass"] = Field(
        "plain", description="Wall surface: siding = horizontal boards; glass = a glazed office facade.")
    roof: Literal["plain", "tile", "shingle", "slate", "metal", "membrane"] = Field(
        "plain", description="Pitched-roof covering (flat roofs show their walls' tops, kept plain).")
    weathering: Literal["new", "lived_in", "old"] = Field("lived_in", description="Grime, streaks and faded colour.")


class Placement(BaseModel):
    """Where the building stands in a larger scene (a street, a district). Applied as an object
    transform, so identical buildings can share one mesh. The default puts it at the origin."""
    x: float = Field(0.0, ge=-5000, le=5000, description="World position of the local origin (m).")
    y: float = Field(0.0, ge=-5000, le=5000)
    rotation_deg: float = Field(0.0, ge=-180, le=180, description="Counter-clockwise, seen from above.")


BUILDING_TYPES = ("generic", "house", "townhouse", "mall")


class MassingFields(BaseModel):
    building_type: Literal["generic", "house", "townhouse", "mall"] = Field(
        "generic", description="What kind of building this is: house (detached), townhouse (a row of terraced houses), "
                               "mall (shops: a strip mall or shopping plaza), or generic. A label only: it changes no "
                               "geometry, but it unlocks the search over that type's details.")
    ground_floor_height: float = Field(3.6, ge=3.0, le=6.0, description="First storey of ground masses.")
    floor_height: float = Field(3.0, ge=2.5, le=4.5, description="Every other storey.")
    palette: Palette = Field(default_factory=Palette)
    masses: list[MassLayout] = Field(default_factory=lambda: [MassLayout()], min_length=1, max_length=6)


class BuildingSpecFields(MassingFields):
    details: list[MassDetails] = Field(default_factory=lambda: [MassDetails(has_door=True)],
                                       description="One entry per mass, same order as masses.")
    placement: Placement = Field(default_factory=Placement)
    finish: Optional[Finish] = Field(None, description="Surface materials for textured renders; null = flat colours.")


def blank_details() -> MassDetails:
    return MassDetails(facade=FacadeSpec(windows_per_floor=0))


# ------------------------------------------------------------------- geometry
def _rect(m: MassLayout) -> tuple[float, float, float, float]:
    return (m.x - m.width / 2, m.x + m.width / 2, m.y - m.depth / 2, m.y + m.depth / 2)


def _overlap_or_touch(a, b) -> bool:
    return a[0] <= b[1] + TOL and b[0] <= a[1] + TOL and a[2] <= b[3] + TOL and b[2] <= a[3] + TOL


def _inside(inner, outer) -> bool:
    return (inner[0] >= outer[0] - TOL and inner[1] <= outer[1] + TOL
            and inner[2] >= outer[2] - TOL and inner[3] <= outer[3] + TOL)


def _on_shaped(child: MassLayout, parent: MassLayout) -> bool:
    """A mass standing on a shaped mass: its corners inside the parent's outline, and clear of any court."""
    outline = parent.outline()
    if not all(fp.inside_convex(outline, p) for p in child.outline()):
        return False
    court = parent.court()
    if court:
        x0, x1, y0, y1 = _rect(child)
        cx0, cx1, cy0, cy1 = court[0][0], court[1][0], court[0][1], court[2][1]
        if x0 < cx1 - TOL and cx0 < x1 - TOL and y0 < cy1 - TOL and cy0 < y1 - TOL:
            return False
    return True


class BuildingSpec(BuildingSpecFields):
    """A validated composite building."""

    @model_validator(mode="after")
    def _check(self) -> "BuildingSpec":
        errs: list[str] = []
        ms, ds = self.masses, self.details
        if len(ds) != len(ms):
            raise ValueError(f"details must have one entry per mass: {len(ms)} masses but {len(ds)} details")
        for i, m in enumerate(ms):
            tag = f"mass {i} ({m.name})"
            if m.on_top_of is not None:
                p = m.on_top_of
                if p >= i:
                    errs.append(f"{tag}: on_top_of must point to an earlier mass (index < {i})")
                    continue
                if ms[p].roof.type != RoofType.flat:
                    errs.append(f"{tag} stands on mass {p}, so mass {p} must have a flat roof")
                if not _inside(_rect(m), _rect(ms[p])):
                    errs.append(f"{tag}: footprint must lie within the footprint of mass {p} it stands on")
                elif ms[p].is_shaped() and not _on_shaped(m, ms[p]):
                    errs.append(f"{tag}: footprint must lie on the roof of mass {p} ({ms[p].shape.kind}); keep it inside "
                                f"that outline" + (" and off the open court" if ms[p].court() else ""))
            elif i > 0 and not any(
                ms[j].on_top_of is None and _overlap_or_touch(_rect(m), _rect(ms[j])) for j in range(i)
            ):
                errs.append(f"{tag}: ground masses must touch or overlap an earlier ground mass")
            if (m.roof.type in PITCHED or m.roof.type in CENTRED) and m.roof.height < 0.5:
                errs.append(f"{tag}: {m.roof.type.value} roof needs roof.height >= 0.5")
            if m.roof.type == RoofType.dome and m.roof.height > 0.8 * min(m.width, m.depth):
                errs.append(f"{tag}: a dome can rise at most 0.8 x the smaller footprint side ({0.8 * min(m.width, m.depth):.1f} m)")
            if m.roof.type == RoofType.dome and abs(m.width - m.depth) > 0.25 * max(m.width, m.depth) and not m.is_shaped():
                errs.append(f"{tag}: a dome needs a roughly square footprint (width and depth within 25%), or a circle "
                            f"or polygon shape")
            if m.roof.profile is not None and m.roof.type != RoofType.dome:
                errs.append(f"{tag}: roof.profile is for domes only; set it to null")
            if m.roof.type == RoofType.mansard and m.roof.height > 0.6 * min(m.width, m.depth):
                errs.append(f"{tag}: mansard roof.height must be at most 0.6 x the smaller footprint side")
            if m.is_shaped():
                errs += self._check_shape(i, tag)
            errs += self._check_details(i, tag)
        xs = [v for m in ms for v in _rect(m)[:2]]
        ys = [v for m in ms for v in _rect(m)[2:]]
        if max(xs) - min(xs) > 100 or max(ys) - min(ys) > 100:
            errs.append("the whole building must fit within 100 m x 100 m")
        if errs:
            raise ValueError("; ".join(errs))
        return self

    def _check_shape(self, i: int, tag: str) -> list[str]:
        """Shaped footprints: roof, facade direction, court size, and front details that need a straight front."""
        m, d, f = self.masses[i], self.details[i], self.details[i].facade
        kind, errs = m.shape.kind, []
        if m.roof.type in (RoofType.gable, RoofType.mansard):
            errs.append(f"{tag}: a {kind} footprint cannot take a {m.roof.type.value} roof; use flat, hip, dome or spire "
                        f"(or shape null for a {m.roof.type.value} roof)")
        if kind == "courtyard" and m.roof.type in CENTRED:
            errs.append(f"{tag}: a courtyard cannot take a {m.roof.type.value} roof (it has an open middle); use flat or hip")
        if d.dormers:
            errs.append(f"{tag}: dormers are not built on {kind} footprints yet; set dormers to 0")
        if d.facade_side != "front":
            errs.append(f"{tag}: facade_side must be 'front' on a {kind} footprint; turn the building with its "
                        f"shape instead")
        if kind == "courtyard":
            wing = fp.wing_width(m.shape.model_dump(), m.width, m.depth)
            cw, cd = m.width - 2 * wing, m.depth - 2 * wing
            if wing < 2.5:
                errs.append(f"{tag}: the courtyard's wings are only {wing:.1f} m wide; make the footprint bigger or "
                            f"lower shape.court (wings must be at least 2.5 m)")
            if min(cw, cd) < 3.0:
                errs.append(f"{tag}: the court is only {cw:.1f} x {cd:.1f} m; raise shape.court or enlarge the "
                            f"footprint (the court must be at least 3 m each way)")
        if kind == "circle":
            facet = min(e[2] for e in fp.edges(m.outline()))
            if f.windows_per_floor > fp.CIRCLE_SEGMENTS // 2:
                errs.append(f"{tag}: a circle takes at most {fp.CIRCLE_SEGMENTS // 2} windows_per_floor "
                            f"(windows across its front half)")
            if f.windows_per_floor and f.window_width > 0.85 * facet:
                errs.append(f"{tag}: windows on this circle's {facet:.2f} m wall facets can be at most "
                            f"{0.85 * facet:.2f} m wide; lower window_width or make the circle bigger")
        if m.front_run() is None:
            front = [k for k, on in (("has_door", d.has_door), ("storefront", f.storefront), ("porch", d.porch is not None),
                                     ("front_steps", d.front_steps), ("bay_windows", d.bay_windows),
                                     ("garage_door", d.garage_door), ("canopy", f.canopy), ("sign_band", f.sign_band),
                                     ("curtain_wall", f.curtain_wall), ("units", d.units > 1),
                                     ("portico", d.portico is not None), ("colonnade", d.colonnade is not None)) if on]
            if front:
                hint = "use polygon with more sides, or" if kind == "polygon" else "use polygon (sides >= 6) or"
                errs.append(f"{tag}: a {kind} footprint has no straight front wall for {', '.join(front)}; {hint} put "
                            f"them on another mass")
        return errs

    def _check_columns(self, i: int, tag: str) -> list[str]:
        """Bay shapes and oriels, porticos and colonnades (ground masses with a straight front)."""
        m, d, f = self.masses[i], self.details[i], self.details[i].facade
        errs = []
        if (d.bay_shape is not None or d.bay_start_floor is not None) and not d.bay_windows:
            errs.append(f"{tag}: bay_shape and bay_start_floor need bay_windows >= 1")
        if d.bay_start_floor is not None and d.bay_start_floor >= m.num_floors:
            errs.append(f"{tag}: bay_start_floor must be below the top storey (at most {m.num_floors - 1})")
        if d.portico is not None:
            pt = d.portico
            if not d.has_door:
                errs.append(f"{tag}: a portico stands in front of the door, so set has_door true or remove it")
            if d.porch is not None:
                errs.append(f"{tag}: choose a porch or a portico, not both")
            if d.units > 1:
                errs.append(f"{tag}: a portico needs units = 1 (it is centred on the one door)")
            if pt.storeys > m.num_floors:
                errs.append(f"{tag}: portico.storeys ({pt.storeys}) must be at most num_floors ({m.num_floors})")
            elif d.has_door:
                along = self.facade_extent(i)[0]
                pw = min(pt.width_fraction * along, along - 0.2)
                height = sum(self.floor_heights(i)[:pt.storeys]) - 0.6
                dia = min(max(0.1 * height, 0.35), 1.0)
                if pw < d.door_width + 2 * dia + 0.6:
                    errs.append(f"{tag}: the portico ({pw:.1f} m) is too narrow for the door and its columns; raise "
                                f"portico.width_fraction or use a narrower door")
                elif (pw - dia - 0.2) / (pt.columns - 1) < dia + 0.6:
                    most = max(2, int((pw - dia - 0.2) / (dia + 0.6)) + 1)
                    errs.append(f"{tag}: {pt.columns} columns {dia:.2f} m thick do not fit across the {pw:.1f} m portico; "
                                f"use at most {most} columns or a wider portico")
        if d.colonnade is not None:
            used = [k for k, on in (("porch", d.porch is not None), ("portico", d.portico is not None),
                                    ("canopy", f.canopy), ("front_steps", d.front_steps),
                                    ("ground-floor bay_windows", d.bay_windows and not d.bay_start_floor)) if on]
            if used:
                errs.append(f"{tag}: a colonnade covers the whole ground-floor front, so it cannot go with {', '.join(used)}")
            if self.facade_extent(i)[0] < 6.0:
                errs.append(f"{tag}: a colonnade needs a front at least 6 m long")
        return errs

    def _check_details(self, i: int, tag: str) -> list[str]:
        m, d, f = self.masses[i], self.details[i], self.details[i].facade
        ground = m.on_top_of is None
        errs = []
        if m.is_shaped() and m.front_run() is None:   # no straight front: _check_shape reports front details
            if d.has_balconies and m.num_floors < 2:
                errs.append(f"{tag}: balconies need at least 2 storeys")
            if d.dormers:
                errs.append(f"{tag}: dormers need a gable, hip or mansard roof")
            if f.windows_per_floor and f.window_sill_height + f.window_height > min(self.floor_heights(i)) - 0.25:
                errs.append(f"{tag}: window_sill_height + window_height must be at most "
                            f"{min(self.floor_heights(i)) - 0.25:.2f} m")
            if d.rooftop_units and any(o.on_top_of == i for o in self.masses):
                errs.append(f"{tag}: remove rooftop_units, another mass stands on this roof")
            return errs
        if f.windows_per_floor > 0:
            used = f.windows_per_floor * f.window_width
            along = self.facade_extent(i)[0]
            if used > 0.85 * along:
                errs.append(f"{tag}: {f.windows_per_floor} windows x {f.window_width} m = {used:.1f} m does not fit "
                            f"on its {along} m front (max {0.85 * along:.1f} m)")
            lowest = min(self.floor_heights(i))
            if f.window_sill_height + f.window_height > lowest - 0.25:
                errs.append(f"{tag}: window_sill_height + window_height must be at most {lowest - 0.25:.2f} m")
        if not ground and (d.has_door or f.storefront):
            errs.append(f"{tag}: doors and storefronts are only allowed on ground masses (on_top_of null)")
        if d.has_door:
            base = ground_front_levels(self.ground_floor_height, d.door_height, d.front_steps, d.porch is not None,
                                       f.storefront, f.sign_band, f.canopy)["door_base"]
            if base == 0 and d.door_height > self.ground_floor_height - 0.2:
                errs.append(f"{tag}: door_height must be at most ground_floor_height - 0.2 = {self.ground_floor_height - 0.2:.2f} m")
            elif base > 0 and d.door_height + base > self.ground_floor_height - 0.2:
                errs.append(f"{tag}: the door stands {base:.2f} m up (steps or porch floor), so door_height must be at most "
                            f"{self.ground_floor_height - 0.2 - base:.2f} m; lower it, use fewer front_steps or raise ground_floor_height")
            along = self.facade_extent(i)[0]
            if d.door_width > 0.5 * along / d.units:
                errs.append(f"{tag}: door_width must be at most half the mass width" if d.units == 1 else
                            f"{tag}: door_width must be at most half the unit width ({along / d.units:.1f} m / 2)")
        errs += self._check_new_details(i, tag)
        if d.has_balconies and m.num_floors < 2:
            errs.append(f"{tag}: balconies need at least 2 storeys")
        if d.dormers and m.roof.type not in PITCHED:
            errs.append(f"{tag}: dormers need a gable, hip or mansard roof")
        if d.rooftop_units and m.roof.type != RoofType.flat:
            errs.append(f"{tag}: rooftop_units need a flat roof")
        if d.rooftop_units and any(o.on_top_of == i for o in self.masses):
            errs.append(f"{tag}: remove rooftop_units, another mass stands on this roof")
        return errs

    def _check_new_details(self, i: int, tag: str) -> list[str]:
        """Units, entrances, bays, garages, shop canopies and sign bands, glazed fronts."""
        m, d, f = self.masses[i], self.details[i], self.details[i].facade
        ground = m.on_top_of is None
        errs = []
        along = self.facade_extent(i)[0]
        uw = along / d.units
        if d.units > 1:
            if uw < 3.5:
                errs.append(f"{tag}: {d.units} units make each one {uw:.1f} m wide; units must be at least 3.5 m wide")
            if f.windows_per_floor % d.units:
                errs.append(f"{tag}: windows_per_floor ({f.windows_per_floor}) must be a multiple of units ({d.units}) "
                            f"so every unit gets the same windows")
        if not ground:
            used = [k for k, on in (("porch", d.porch is not None), ("front_steps", d.front_steps), ("garage_door", d.garage_door),
                                    ("bay_windows", d.bay_windows), ("canopy", f.canopy), ("sign_band", f.sign_band),
                                    ("portico", d.portico is not None), ("colonnade", d.colonnade is not None)) if on]
            if used:
                errs.append(f"{tag}: {', '.join(used)} are only allowed on ground masses (on_top_of null)")
            return errs
        if (d.porch is not None or d.front_steps) and not d.has_door:
            errs.append(f"{tag}: a porch or front_steps lead to a door, so set has_door true or remove them")
        if d.garage_door and f.storefront:
            errs.append(f"{tag}: a mass cannot have both a storefront and a garage_door")
        if d.bay_windows and f.storefront and not d.bay_start_floor:
            errs.append(f"{tag}: bay_windows replace ordinary windows, so they cannot go on a storefront mass "
                        f"(an oriel, bay_start_floor >= 1, can)")
        errs += self._check_columns(i, tag)
        if d.bay_windows and f.windows_per_floor == 0:
            errs.append(f"{tag}: bay_windows sit on window columns, so windows_per_floor must be at least units")
        if f.sign_band and not f.storefront:
            errs.append(f"{tag}: sign_band goes above shop windows, so it needs storefront true")
        lv = ground_front_levels(self.ground_floor_height, d.door_height if d.has_door else 0.0, d.front_steps,
                                 d.porch is not None, f.storefront, f.sign_band, f.canopy)
        if lv["band"] and lv["band"][1] - lv["band"][0] < 0.5:
            errs.append(f"{tag}: no room for a sign_band above the door and shop windows; raise ground_floor_height "
                        f"to at least {self.ground_floor_height + 0.5 - (lv['band'][1] - lv['band'][0]):.2f} m or lower door_height")
        _, plan_errs = front_plan(0.0, along, d.units, f.windows_per_floor if f.windows_per_floor % d.units == 0 else 0,
                                  f.window_width, d.has_door, d.door_width, d.door_position, d.garage_door,
                                  d.porch.width_fraction if d.porch else None, d.bay_windows)
        errs += [f"{tag}: {e}" for e in plan_errs]
        return errs

    # ---- derived geometry (shared with the Blender script through the build payload)
    def floor_heights(self, i: int) -> list[float]:
        m = self.masses[i]
        if m.on_top_of is None:
            return [self.ground_floor_height] + [self.floor_height] * (m.num_floors - 1)
        return [self.floor_height] * m.num_floors

    def base_z(self, i: int) -> float:
        m = self.masses[i]
        return 0.0 if m.on_top_of is None else self.wall_top(m.on_top_of)

    def wall_top(self, i: int) -> float:
        return self.base_z(i) + sum(self.floor_heights(i))

    def roof_top(self, i: int) -> float:
        r = self.masses[i].roof
        return self.wall_top(i) + (r.parapet_height if r.type == RoofType.flat else r.height)

    def total_floors(self, i: int) -> int:
        m = self.masses[i]
        return m.num_floors + (0 if m.on_top_of is None else self.total_floors(m.on_top_of))

    @property
    def total_height(self) -> float:
        return max(self.roof_top(i) for i in range(len(self.masses)))

    @property
    def total_width(self) -> float:
        xs = [v for m in self.masses for v in _rect(m)[:2]]
        return max(xs) - min(xs)

    def facade_extent(self, i: int) -> tuple[float, float]:
        """(length of the facade, length of the side walls): (width, depth), swapped for a mass facing left or right."""
        m = self.masses[i]
        if m.is_shaped():                         # the straight front wall (the whole width for a circle)
            run = m.front_run()
            return (round(run[1] - run[0], 4) if run else m.width, m.depth)
        return (m.width, m.depth) if self.details[i].facade_side == "front" else (m.depth, m.width)

    def side_windows(self, i: int) -> int:
        m, f = self.masses[i], self.details[i].facade
        if f.windows_per_floor == 0 or self.details[i].party_walls:
            return 0
        along, across = self.facade_extent(i)
        n = round(f.windows_per_floor * across / along)
        while n > 0 and n * f.window_width > 0.85 * across:
            n -= 1
        return n

    def massing_only(self) -> "BuildingSpec":
        """Same massing with every detail switched off (used by the massing stage)."""
        return BuildingSpec(**{**self.model_dump(), "details": [blank_details().model_dump() for _ in self.masses]})

    def geometry_key(self) -> str:
        """Identical keys mean identical meshes (placement excluded), so they can be instanced."""
        return self.model_copy(update={"placement": Placement()}).model_dump_json()

    def build_payload(self) -> dict:
        """Everything the Blender script needs, with derived geometry precomputed."""
        masses = []
        for i, (m, d) in enumerate(zip(self.masses, self.details)):
            fh = self.floor_heights(i)
            bottoms = [self.base_z(i) + sum(fh[:k]) for k in range(len(fh))]
            masses.append({
                **m.model_dump(mode="json"), **d.model_dump(mode="json"),
                "index": i, "is_ground": m.on_top_of is None, "base_z": self.base_z(i),
                "floor_heights": fh, "floor_bottoms": bottoms, "wall_top": self.wall_top(i),
                "side_windows": self.side_windows(i),
                "has_child": any(o.on_top_of == i for o in self.masses),
            })
            if m.is_shaped():                       # outline precomputed for pba.geometry.build_shaped_mass
                court, run = m.court(), m.front_run()
                masses[-1].update(outline=[list(p) for p in m.outline()], court=[list(p) for p in court] if court else None,
                                  front_run=list(run) if run else None)
            else:                                   # absent for rectangles: the payload stays as it was
                masses[-1].pop("shape", None)
            for key in ("bay_shape", "bay_start_floor", "portico", "colonnade"):
                if masses[-1].get(key) is None:
                    masses[-1].pop(key, None)
            if masses[-1]["roof"].get("profile") is None:
                masses[-1]["roof"].pop("profile", None)
        out = {"palette": self.palette.model_dump(), "masses": masses, "placement": self.placement.model_dump()}
        if self.finish is not None:                     # absent without a finish: the payload stays as it was
            out["finish"] = self.finish.model_dump()
        return out


def validate_spec(data: dict) -> tuple[BuildingSpec | None, list[str]]:
    """Validate a raw dict. Returns (spec, []) or (None, [readable error messages])."""
    try:
        return BuildingSpec.model_validate(data), []
    except Exception as exc:  # pydantic.ValidationError
        if callable(getattr(exc, "errors", None)):
            msgs = []
            for e in exc.errors():
                loc = ".".join(str(p) for p in e.get("loc", ()))
                msg = str(e.get("msg", "")).removeprefix("Value error, ")
                msgs.append(f"{loc}: {msg}" if loc else msg)
            return None, msgs
        return None, [str(exc)]


# ------------------------------------------------------------ evaluation helpers
FEATURES = ("storefront", "cornice", "floor_bands", "pilasters", "balconies", "dormers", "chimneys", "rooftop_units")


FEATURES_EXT = ("porch", "front_steps", "bay_windows", "garage_door", "units", "party_walls", "sign_band", "canopy",
                "curtain_wall", "turned_facade")


def feature_set_ext(s: BuildingSpec) -> dict[str, bool]:
    """The building-type details, reported apart from FEATURES so older benchmark numbers stay comparable."""
    f = {k: False for k in FEATURES_EXT}
    for d in s.details:
        f["porch"] |= d.porch is not None
        f["front_steps"] |= d.front_steps > 0
        f["bay_windows"] |= d.bay_windows > 0
        f["garage_door"] |= d.garage_door
        f["units"] |= d.units > 1
        f["party_walls"] |= d.party_walls
        f["sign_band"] |= d.facade.sign_band
        f["canopy"] |= d.facade.canopy
        f["curtain_wall"] |= d.facade.curtain_wall
        f["turned_facade"] |= d.facade_side != "front"
    return f


FEATURES_SHAPE = ("shaped_footprint", "dome", "spire", "portico", "colonnade", "shaped_bays", "oriel")


def shape_kinds(s: BuildingSpec) -> list[str]:
    """Each mass's footprint kind, sorted (rect for masses without a shape)."""
    return sorted((m.shape.kind if m.shape else "rect") for m in s.masses)


def feature_set_shape(s: BuildingSpec) -> dict[str, bool]:
    """Version 12 details, reported apart from FEATURES and FEATURES_EXT so older numbers stay comparable."""
    return {
        "shaped_footprint": any(m.is_shaped() for m in s.masses),
        "dome": any(m.roof.type == RoofType.dome for m in s.masses),
        "spire": any(m.roof.type == RoofType.spire for m in s.masses),
        "portico": any(d.portico is not None for d in s.details),
        "colonnade": any(d.colonnade is not None for d in s.details),
        "shaped_bays": any(d.bay_windows and d.bay_shape not in (None, "angled") for d in s.details),
        "oriel": any(d.bay_windows and d.bay_start_floor for d in s.details),
    }


def feature_set(s: BuildingSpec) -> dict[str, bool]:
    f = {k: False for k in FEATURES}
    for d in s.details:
        f["storefront"] |= d.facade.storefront
        f["cornice"] |= d.facade.cornice
        f["floor_bands"] |= d.facade.floor_bands
        f["pilasters"] |= d.facade.pilasters
        f["balconies"] |= d.has_balconies
        f["dormers"] |= d.dormers > 0
        f["chimneys"] |= d.chimneys > 0
        f["rooftop_units"] |= d.rooftop_units > 0
    return f


def param_report(pred: BuildingSpec, truth: BuildingSpec) -> dict:
    """Scale-invariant comparison of a recovered spec with ground truth.

    One image cannot reveal absolute size, so lengths are compared as ratios."""
    fp, ft = feature_set(pred), feature_set(truth)
    ep, et = feature_set_ext(pred), feature_set_ext(truth)
    tallest = lambda s: max(s.total_floors(i) for i in range(len(s.masses)))
    return {
        "mass_count_correct": len(pred.masses) == len(truth.masses),
        "stacked_correct": any(m.on_top_of is not None for m in pred.masses)
        == any(m.on_top_of is not None for m in truth.masses),
        "tallest_floors_correct": tallest(pred) == tallest(truth),
        "roof_types_correct": sorted(m.roof.type.value for m in pred.masses)
        == sorted(m.roof.type.value for m in truth.masses),
        "main_windows_correct": pred.details[0].facade.windows_per_floor == truth.details[0].facade.windows_per_floor,
        "feature_accuracy": sum(fp[k] == ft[k] for k in FEATURES) / len(FEATURES),
        "building_type_correct": pred.building_type == truth.building_type,
        "type_feature_accuracy": sum(ep[k] == et[k] for k in FEATURES_EXT) / len(FEATURES_EXT),
        "shape_kinds_correct": shape_kinds(pred) == shape_kinds(truth),
        "shape_feature_accuracy": sum(feature_set_shape(pred)[k] == feature_set_shape(truth)[k] for k in FEATURES_SHAPE)
        / len(FEATURES_SHAPE),
        "aspect_ratio_rel_error": abs(pred.total_height / pred.total_width - truth.total_height / truth.total_width)
        / (truth.total_height / truth.total_width),
    }


# ----------------------------------------------------------------- sampling
LAYOUTS = ("single", "L", "T", "U", "podium_tower", "setback")
PALETTES = [
    dict(wall="#d9cbb0", roof="#6b4f3a", trim="#f2efe6"),
    dict(wall="#b5651d", roof="#4a3b32", trim="#e8dcc8"),
    dict(wall="#c0c0c0", roof="#555555", trim="#e6e6e6"),
    dict(wall="#8b4513", roof="#3b2f2a", trim="#d8c8a8"),
    dict(wall="#a9b8c2", roof="#34495e", trim="#f5f5f5"),
    dict(wall="#e8e0d0", roof="#7a3b2e", trim="#ffffff"),
]


def _rand_roof(rng: random.Random, w: float, d: float, flat_only: bool = False) -> dict:
    if flat_only:
        return {"type": "flat", "parapet_height": round(rng.uniform(0.3, 1.0), 2)}
    t = rng.choice(["flat", "flat", "gable", "hip", "mansard"])
    if t == "flat":
        return {"type": "flat", "parapet_height": round(rng.uniform(0.3, 1.0), 2)}
    h = round(rng.uniform(2.0, min(5.0, 0.5 * min(w, d))), 2)
    return {"type": t, "height": h, "ridge_axis": rng.choice(["x", "y"])}


def _rand_layout(rng: random.Random, kind: str) -> list[dict]:
    w, d = round(rng.uniform(14, 32), 1), round(rng.uniform(9, 16), 1)
    n = rng.randint(2, 6)
    if kind == "single":
        return [dict(name="main", width=w, depth=d, num_floors=n, roof=_rand_roof(rng, w, d))]
    if kind in ("L", "T", "U"):
        main = dict(name="main", width=w, depth=d, num_floors=n, roof=_rand_roof(rng, w, d))
        ww, fwd = round(rng.uniform(6, 0.35 * w + 2), 1), round(rng.uniform(4, 9), 1)
        wd = round(d / 2 + fwd, 1)
        wy = round((-d / 2 - fwd) / 2, 2)
        wn = max(1, n + rng.choice([-1, 0, 0, 1]))
        right = dict(name="right wing", x=round(w / 2 - ww / 2, 2), y=wy, width=ww, depth=wd,
                     num_floors=wn, roof=_rand_roof(rng, ww, wd))
        if kind == "L":
            return [main, right]
        if kind == "T":
            return [main, {**right, "name": "centre wing", "x": 0.0}]
        left = {**right, "name": "left wing", "x": -right["x"]}
        return [main, right, left]
    if kind == "podium_tower":
        pw, pd = round(rng.uniform(24, 40), 1), round(rng.uniform(16, 26), 1)
        tw, td = round(pw * rng.uniform(0.35, 0.6), 1), round(pd * rng.uniform(0.4, 0.7), 1)
        tx = round(rng.uniform(-(pw - tw) / 2 + 1, (pw - tw) / 2 - 1) * 0.5, 2)
        return [
            dict(name="podium", width=pw, depth=pd, num_floors=rng.randint(1, 3), roof=_rand_roof(rng, pw, pd, True)),
            dict(name="tower", x=tx, width=tw, depth=td, num_floors=rng.randint(6, 16), on_top_of=0,
                 roof=_rand_roof(rng, tw, td, rng.random() < 0.7)),
        ]
    # setback: 2 or 3 tiers, each inset from the one below
    tiers, cw, cd = [], w + 6, d + 4
    for k in range(rng.choice([2, 3])):
        last = k == 2 or (k == 1 and rng.random() < 0.5)
        tiers.append(dict(name=f"tier {k + 1}", width=round(cw, 1), depth=round(cd, 1), num_floors=rng.randint(2, 5),
                          on_top_of=None if k == 0 else k - 1, roof=_rand_roof(rng, cw, cd, flat_only=not last)))
        if last:
            break
        inset = rng.uniform(1.5, 3.0)
        cw, cd = cw - 2 * inset, cd - 2 * inset
    return tiers


def _rand_details(rng: random.Random, m: dict, gfh: float, fh: float, door: bool) -> dict:
    ground = m.get("on_top_of") is None
    ww = round(rng.uniform(0.9, 1.8), 2)
    max_n = max(1, math.floor(0.85 * m["width"] / ww) - 1)
    roof = m["roof"]["type"]
    return dict(
        facade=dict(
            windows_per_floor=rng.randint(max(1, max_n // 3), min(max_n, 12)),
            window_width=ww,
            window_height=round(rng.uniform(1.0, fh - 1.3), 2),
            window_sill_height=0.8,
            storefront=ground and rng.random() < 0.3,
            cornice=rng.random() < 0.4,
            floor_bands=rng.random() < 0.3,
            pilasters=rng.random() < 0.25,
        ),
        has_door=door,
        door_width=round(rng.uniform(1.2, 2.4), 2),
        door_height=round(rng.uniform(2.2, min(3.2, gfh - 0.3)), 2),
        has_balconies=m["num_floors"] >= 2 and rng.random() < 0.25,
        balcony_depth=round(rng.uniform(0.8, 1.5), 2),
        dormers=rng.randint(1, 4) if roof != "flat" and rng.random() < 0.5 else 0,
        chimneys=rng.randint(1, 2) if rng.random() < 0.3 else 0,
        rooftop_units=rng.randint(1, 3) if roof == "flat" and rng.random() < 0.4 else 0,
    )


def sample_spec(rng: random.Random, kind: str | None = None) -> BuildingSpec:
    """Draw a random valid composite building (rejection sampling). Used for eval targets.

    kind is one of LAYOUTS, one of the building types in pba.typologies.TYPOLOGIES, or one of the shaped
    kinds in pba.shaped.SHAPED_LAYOUTS. A random kind
    is always drawn from LAYOUTS, so older seeds give the same buildings."""
    if kind is not None and kind not in LAYOUTS:
        from .shaped import SHAPED_LAYOUTS, sample_shaped
        if kind in SHAPED_LAYOUTS:
            return sample_shaped(rng, kind)
        from .typologies import TYPOLOGIES, sample_typology
        if kind not in TYPOLOGIES:
            raise ValueError(f"unknown kind {kind!r}: use one of {LAYOUTS + TYPOLOGIES}")
        return sample_typology(rng, kind)
    for _ in range(1000):
        layout = _rand_layout(rng, kind or rng.choice(LAYOUTS))
        gfh, fh = round(rng.uniform(3.6, 4.5), 2), round(rng.uniform(2.9, 3.8), 2)
        for i, m in enumerate(layout):
            if any(o.get("on_top_of") == i for o in layout):
                m["roof"] = {"type": "flat", "parapet_height": m["roof"].get("parapet_height", 0.5)}
        # the entrance goes on the ground mass that sits furthest forward, so it is never hidden
        ground = [i for i, m in enumerate(layout) if m.get("on_top_of") is None]
        door_idx = min(ground, key=lambda i: (round(layout[i].get("y", 0.0) - layout[i]["depth"] / 2, 2), i))
        data = dict(
            ground_floor_height=gfh, floor_height=fh,
            palette={**rng.choice(PALETTES), "window": "#2e3b4e", "door": "#5a3825"},
            masses=layout,
            details=[_rand_details(rng, m, gfh, fh, i == door_idx) for i, m in enumerate(layout)],
        )
        spec, _ = validate_spec(data)
        if spec is not None:
            return spec
    raise RuntimeError("could not sample a valid spec")
