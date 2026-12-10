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
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator

HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")
TOL = 0.05


class RoofType(str, Enum):
    flat = "flat"
    gable = "gable"
    hip = "hip"
    mansard = "mansard"


class Axis(str, Enum):
    x = "x"
    y = "y"


PITCHED = (RoofType.gable, RoofType.hip, RoofType.mansard)


# --------------------------------------------------------------------------- models
class RoofSpec(BaseModel):
    type: RoofType = RoofType.flat
    height: float = Field(0.0, ge=0.0, le=10.0, description="Rise above the walls (gable, hip, mansard).")
    ridge_axis: Axis = Field(Axis.x, description="Gable only: x = ridge parallel to the front, y = gable end faces the front.")
    parapet_height: float = Field(0.6, ge=0.0, le=1.5, description="Flat roofs only.")


class MassLayout(BaseModel):
    name: str = Field("main", max_length=40, description="Short label, e.g. 'main', 'east wing', 'tower'.")
    x: float = Field(0.0, ge=-60, le=60, description="Footprint centre, left/right (m).")
    y: float = Field(0.0, ge=-60, le=60, description="Footprint centre, front/back (m); negative is towards the viewer.")
    width: float = Field(12.0, ge=4.0, le=60.0, description="Size along x (m).")
    depth: float = Field(10.0, ge=4.0, le=40.0, description="Size along y (m).")
    num_floors: int = Field(3, ge=1, le=30)
    on_top_of: Optional[int] = Field(None, ge=0, description="Index of the mass this one stands on (setback tier or tower); null for ground masses.")
    roof: RoofSpec = Field(default_factory=RoofSpec)


class FacadeSpec(BaseModel):
    windows_per_floor: int = Field(4, ge=0, le=24, description="Windows across the front and back on each floor; sides get a proportional count.")
    window_width: float = Field(1.2, ge=0.4, le=3.0)
    window_height: float = Field(1.5, ge=0.5, le=3.0)
    window_sill_height: float = Field(0.9, ge=0.2, le=1.5)
    storefront: bool = Field(False, description="Ground masses only: large shop windows across the front ground floor.")
    cornice: bool = Field(False, description="Projecting band at the top of the walls.")
    floor_bands: bool = Field(False, description="Thin horizontal bands between storeys.")
    pilasters: bool = Field(False, description="Vertical strips between window bays on the front and back.")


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


class Placement(BaseModel):
    """Where the building stands in a larger scene (a street, a district). Applied as an object
    transform, so identical buildings can share one mesh. The default puts it at the origin."""
    x: float = Field(0.0, ge=-5000, le=5000, description="World position of the local origin (m).")
    y: float = Field(0.0, ge=-5000, le=5000)
    rotation_deg: float = Field(0.0, ge=-180, le=180, description="Counter-clockwise, seen from above.")


class MassingFields(BaseModel):
    ground_floor_height: float = Field(3.6, ge=3.0, le=6.0, description="First storey of ground masses.")
    floor_height: float = Field(3.0, ge=2.5, le=4.5, description="Every other storey.")
    palette: Palette = Field(default_factory=Palette)
    masses: list[MassLayout] = Field(default_factory=lambda: [MassLayout()], min_length=1, max_length=6)


class BuildingSpecFields(MassingFields):
    details: list[MassDetails] = Field(default_factory=lambda: [MassDetails(has_door=True)],
                                       description="One entry per mass, same order as masses.")
    placement: Placement = Field(default_factory=Placement)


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
            elif i > 0 and not any(
                ms[j].on_top_of is None and _overlap_or_touch(_rect(m), _rect(ms[j])) for j in range(i)
            ):
                errs.append(f"{tag}: ground masses must touch or overlap an earlier ground mass")
            if m.roof.type in PITCHED and m.roof.height < 0.5:
                errs.append(f"{tag}: {m.roof.type.value} roof needs roof.height >= 0.5")
            if m.roof.type == RoofType.mansard and m.roof.height > 0.6 * min(m.width, m.depth):
                errs.append(f"{tag}: mansard roof.height must be at most 0.6 x the smaller footprint side")
            errs += self._check_details(i, tag)
        xs = [v for m in ms for v in _rect(m)[:2]]
        ys = [v for m in ms for v in _rect(m)[2:]]
        if max(xs) - min(xs) > 100 or max(ys) - min(ys) > 100:
            errs.append("the whole building must fit within 100 m x 100 m")
        if errs:
            raise ValueError("; ".join(errs))
        return self

    def _check_details(self, i: int, tag: str) -> list[str]:
        m, d, f = self.masses[i], self.details[i], self.details[i].facade
        ground = m.on_top_of is None
        errs = []
        if f.windows_per_floor > 0:
            used = f.windows_per_floor * f.window_width
            if used > 0.85 * m.width:
                errs.append(f"{tag}: {f.windows_per_floor} windows x {f.window_width} m = {used:.1f} m does not fit "
                            f"on its {m.width} m front (max {0.85 * m.width:.1f} m)")
            lowest = min(self.floor_heights(i))
            if f.window_sill_height + f.window_height > lowest - 0.25:
                errs.append(f"{tag}: window_sill_height + window_height must be at most {lowest - 0.25:.2f} m")
        if not ground and (d.has_door or f.storefront):
            errs.append(f"{tag}: doors and storefronts are only allowed on ground masses (on_top_of null)")
        if d.has_door:
            if d.door_height > self.ground_floor_height - 0.2:
                errs.append(f"{tag}: door_height must be at most ground_floor_height - 0.2 = {self.ground_floor_height - 0.2:.2f} m")
            if d.door_width > 0.5 * m.width:
                errs.append(f"{tag}: door_width must be at most half the mass width")
        if d.has_balconies and m.num_floors < 2:
            errs.append(f"{tag}: balconies need at least 2 storeys")
        if d.dormers and m.roof.type not in PITCHED:
            errs.append(f"{tag}: dormers need a gable, hip or mansard roof")
        if d.rooftop_units and m.roof.type != RoofType.flat:
            errs.append(f"{tag}: rooftop_units need a flat roof")
        if d.rooftop_units and any(o.on_top_of == i for o in self.masses):
            errs.append(f"{tag}: remove rooftop_units, another mass stands on this roof")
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

    def side_windows(self, i: int) -> int:
        m, f = self.masses[i], self.details[i].facade
        if f.windows_per_floor == 0:
            return 0
        n = round(f.windows_per_floor * m.depth / m.width)
        while n > 0 and n * f.window_width > 0.85 * m.depth:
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
        return {"palette": self.palette.model_dump(), "masses": masses, "placement": self.placement.model_dump()}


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
    """Draw a random valid composite building (rejection sampling). Used for eval targets."""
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
