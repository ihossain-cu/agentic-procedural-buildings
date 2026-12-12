"""Building geometry in plain Python (no Blender required).

This module turns a building payload (BuildingSpec.build_payload()) into one
merged mesh: a vertex list, a face list and a material index per face. It runs
both inside Blender (blender/build_building.py writes the result into a mesh)
and in ordinary Python, where it is unit-tested and used for previews.

Coordinates are the building's LOCAL frame: x along the front, y away from the
viewer, z up, origin at the footprint centre of the main mass on the ground.
A Placement (position + rotation) is applied by the caller, as an object
transform in Blender, so identical buildings can share one mesh (instancing).

Must not import anything outside the standard library: Blender's Python does
not have pydantic, numpy or the rest of this project's dependencies.
"""

import math

from . import footprint as fp

OVERHANG = 0.3
PROTRUDE = 0.03  # window and door panels stand this far proud of the wall
MATERIALS = ("wall", "window", "roof", "door", "trim", "railing")
_MAT = {name: k for k, name in enumerate(MATERIALS)}

# Box faces, wound counter-clockwise seen from outside (outward normals):
# bottom, top, front (-y), right (+x), back (+y), left (-x)
_BOX_FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def _newell(points):
    nx = ny = nz = 0.0
    for k, (x1, y1, z1) in enumerate(points):
        x2, y2, z2 = points[(k + 1) % len(points)]
        nx += (y1 - y2) * (z1 + z2)
        ny += (z1 - z2) * (x1 + x2)
        nz += (x1 - x2) * (y1 + y2)
    return nx, ny, nz


class Geometry:
    """Accumulates boxes and polyhedra into one mesh with per-face materials."""

    def __init__(self):
        self.verts = []
        self.faces = []
        self.face_materials = []
        self.parts = 0
        self.part_ranges = []  # (first_vert, end_vert, first_face, end_face) per primitive

    # -- primitives -------------------------------------------------------
    def box(self, name, center, size, mat):
        cx, cy, cz = center
        sx, sy, sz = size
        x0, x1, y0, y1, z0, z1 = cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2, cz - sz / 2, cz + sz / 2
        base = len(self.verts)
        self.verts += [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                       (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        f0 = len(self.faces)
        for f in _BOX_FACES:
            self.faces.append(tuple(base + i for i in f))
            self.face_materials.append(_MAT[mat])
        self.parts += 1
        self.part_ranges.append((base, len(self.verts), f0, len(self.faces)))

    def prism(self, name, outline, z0, z1, mat):
        """A vertical prism over a convex outline [(x, y), ...] (bay windows, slanted panels)."""
        n = len(outline)
        verts = [(x, y, z0) for x, y in outline] + [(x, y, z1) for x, y in outline]
        faces = [tuple(range(n)), tuple(range(n, 2 * n))] + [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)]
        self.poly(name, verts, faces, mat)

    def extrude(self, name, outline, z0, z1, mat, hole=None):
        """A vertical prism over a convex counter-clockwise outline [(x, y), ...], optionally with a hole
        (a convex counter-clockwise outline with the same number of points, paired vertex for vertex,
        e.g. a courtyard or the inside of a parapet). Faces are wound explicitly, so the solid between
        outline and hole gets outward normals; the caps of a ring are convex quads."""
        n = len(outline)
        verts = [(x, y, z0) for x, y in outline] + [(x, y, z1) for x, y in outline]
        faces = [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)]
        if hole is None:
            faces += [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
        else:
            if len(hole) != n:
                raise ValueError("extrude: the hole must have as many points as the outline")
            h = 2 * n
            verts += [(x, y, z0) for x, y in hole] + [(x, y, z1) for x, y in hole]
            for k in range(n):
                k1 = (k + 1) % n
                faces.append((h + k1, h + k, h + n + k, h + n + k1))                # wall facing into the hole
                faces.append((n + k, n + k1, h + n + k1, h + n + k))                # top of the ring
                faces.append((k1, k, h + k, h + k1))                                # bottom of the ring
        base, f0 = len(self.verts), len(self.faces)
        self.verts += verts
        for f in faces:
            self.faces.append(tuple(base + i for i in f))
            self.face_materials.append(_MAT[mat])
        self.parts += 1
        self.part_ranges.append((base, len(self.verts), f0, len(self.faces)))

    def panel(self, name, p, q, along, width, z0, z1, out0, out1, mat):
        """A thin upright panel on the wall edge p -> q (outward normal to its right): centred `along`
        metres from p, `width` wide, standing out0..out1 metres in front of the wall (windows, pilasters)."""
        dx, dy = q[0] - p[0], q[1] - p[1]
        ln = math.hypot(dx, dy)
        tx, ty = dx / ln, dy / ln
        nx, ny = ty, -tx
        a, c = along - width / 2, along + width / 2
        pts = [(p[0] + tx * a + nx * out0, p[1] + ty * a + ny * out0), (p[0] + tx * c + nx * out0, p[1] + ty * c + ny * out0),
               (p[0] + tx * c + nx * out1, p[1] + ty * c + ny * out1), (p[0] + tx * a + nx * out1, p[1] + ty * a + ny * out1)]
        self.extrude(name, pts[::-1], z0, z1, mat)    # counter-clockwise seen from above

    def solid(self, name, verts, faces, mat):
        """A closed solid whose faces are already wound counter-clockwise seen from outside (non-convex
        roofs: onion domes, the roof round a courtyard). Nothing is re-wound."""
        base, f0 = len(self.verts), len(self.faces)
        self.verts += [tuple(v) for v in verts]
        for f in faces:
            self.faces.append(tuple(base + i for i in f))
            self.face_materials.append(_MAT[mat])
        self.parts += 1
        self.part_ranges.append((base, len(self.verts), f0, len(self.faces)))

    def poly(self, name, verts, faces, mat):
        """A closed convex polyhedron (roofs). Faces are re-wound so normals point outward."""
        n = len(verts)
        c = (sum(v[0] for v in verts) / n, sum(v[1] for v in verts) / n, sum(v[2] for v in verts) / n)
        base = len(self.verts)
        f0 = len(self.faces)
        self.verts += [tuple(v) for v in verts]
        for f in faces:
            pts = [verts[i] for i in f]
            nrm = _newell(pts)
            fc = [sum(p[k] for p in pts) / len(pts) for k in range(3)]
            outward = sum(nrm[k] * (fc[k] - c[k]) for k in range(3)) >= 0
            idx = tuple(base + i for i in (f if outward else tuple(reversed(f))))
            self.faces.append(idx)
            self.face_materials.append(_MAT[mat])
        self.parts += 1
        self.part_ranges.append((base, len(self.verts), f0, len(self.faces)))

    # -- queries ----------------------------------------------------------
    def bbox(self, placement=None):
        """(x0, x1, y0, y1, z0, z1), optionally after applying a placement (x, y, rotation_deg)."""
        pts = self.verts if placement is None else [transform_point(v, placement) for v in self.verts]
        xs, ys, zs = zip(*pts)
        return min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)

    def material_counts(self):
        out = {m: 0 for m in MATERIALS}
        for k in self.face_materials:
            out[MATERIALS[k]] += 1
        return out


def face_uvs(g, digits=4):
    """Texture coordinates in metres, one [u, v] per face corner (parallel to g.faces).

    Each face is projected onto its own plane: u runs along the face's horizontal direction and v up
    the face (straight up a wall, up the slope of a roof). Horizontal faces use plan x, y. The
    coordinates are world-scale and absolute, so a brick is 0.215 m long on every wall and courses
    line up across walls and masses. Verts and faces are not changed."""
    out = []
    for f in g.faces:
        pts = [g.verts[i] for i in f]
        nx, ny, nz = _newell(pts)
        n = math.sqrt(nx * nx + ny * ny + nz * nz)
        h = math.hypot(nx, ny)
        if n < 1e-12 or h < 1e-6 * n:                      # horizontal (or degenerate): plan coordinates
            sgn = -1.0 if nz < 0 else 1.0                 # seen from below, mirror so the pattern is not flipped
            out.append([[round(sgn * x, digits), round(y, digits)] for x, y, _ in pts])
            continue
        tx, ty = -ny / h, nx / h                          # horizontal tangent, counter-clockwise seen from outside
        ux, uy, uz = nx / n, ny / n, nz / n
        bx, by, bz = uy * 0.0 - uz * ty, uz * tx - ux * 0.0, ux * ty - uy * tx   # n x t: up the face
        out.append([[round(x * tx + y * ty, digits), round(x * bx + y * by + z * bz, digits)] for x, y, z in pts])
    return out


def transform_point(v, placement):
    """Rotate about the local origin by rotation_deg (counter-clockwise seen from above), then translate."""
    x, y, z = v
    a = math.radians(placement.get("rotation_deg", 0.0))
    ca, sa = math.cos(a), math.sin(a)
    return (placement.get("x", 0.0) + ca * x - sa * y, placement.get("y", 0.0) + sa * x + ca * y, z)


def centers(length, n, start=None):
    start = -length / 2 if start is None else start
    return [start + (j + 0.5) * length / n for j in range(n)]


# --------------------------------------------------------------- front plan
STEP_RISE, STEP_TREAD = 0.17, 0.3
BAY_PROJECT = 0.6             # how far a bay window stands out from the wall (m); its sides are at 45 degrees
GARAGE_HEIGHT = 2.4


def bay_width(ww):
    """Width of a bay window at the wall, for windows ww wide (front face ww + 0.3, 45-degree sides)."""
    return ww + 0.3 + 2 * BAY_PROJECT


def front_plan(cx, w, units=1, n=0, ww=1.2, has_door=False, door_w=1.6, door_pos="centre",
               garage=False, porch_frac=None, bays=0):
    """Where doors, garage doors, porches and bay windows go along a mass's front, unit by unit.

    Shared by the validator (pba/spec.py), which reports the errors, and by build_mass, which uses
    the positions. Returns (plan, errors); all x values are in the building's local frame."""
    errs = []
    uw = w / units
    ucs = [cx] if units == 1 else [cx - w / 2 + (j + 0.5) * uw for j in range(units)]
    k = n // units if n else 0
    gw = min(5.0, 0.6 * uw)
    doors, garages, porches, bay_xs, cols = [], [], [], [], []
    off = 0.0
    if has_door and door_pos != "centre":
        off = uw / 2 - door_w / 2 - 0.5
        if off < door_w / 2:
            errs.append(f"each unit is only {uw:.1f} m wide, too narrow for a door at the {door_pos}; use door_position "
                        f"'centre', fewer units or a narrower door")
        off = max(off, 0.0) * (-1 if door_pos == "left" else 1)
    g_off = None
    if garage:
        if has_door and door_pos == "centre":
            errs.append("a garage_door beside the door needs door_position 'left' or 'right' (the garage takes the other side)")
        g_off = 0.0 if not has_door else (uw / 2 - gw / 2 - 0.4) * (1 if off < 0 else -1)
        if has_door and abs(g_off - off) < door_w / 2 + gw / 2 + 0.3:
            errs.append(f"each unit ({uw:.1f} m) is too narrow for a door and a {gw:.1f} m garage door side by side; "
                        f"use fewer units or a wider mass")
    for uc in ucs:
        if has_door:
            doors.append(uc + off if off else uc)
        if g_off is not None:
            garages.append(uc + g_off)
        if porch_frac is not None and has_door:
            lo, hi = uc - uw / 2 + 0.1, uc + uw / 2 - 0.1       # centred on the door, kept inside the unit
            pw = min(porch_frac * uw, hi - lo)
            a = min(max(uc + off - pw / 2, lo), hi - pw)
            porches.append((a, a + pw))
        if k:
            xs = [uc + u for u in centers(uw, k)]
            cols += xs
            if bays:
                def clear(x, uc=uc):
                    half = bay_width(ww) / 2 + 0.2
                    return (abs(x - uc) + bay_width(ww) / 2 <= uw / 2 - 0.1
                            and all(abs(x - d) >= half + door_w / 2 for d in doors[-1:])
                            and all(abs(x - g) >= half + gw / 2 for g in garages[-1:])
                            and all(x + half <= a or x - half >= c for a, c in porches[-1:]))
                free = sorted((x for x in xs if clear(x)), key=lambda x: (-abs(x - (doors[-1] if doors else uc)), x))
                bay_xs += sorted(free[:bays])
                if len(free) < bays and not any("bay_windows <=" in e for e in errs):
                    errs.append(f"only {len(free)} window column(s) in each unit are clear of the door, garage and porch, "
                                f"so set bay_windows <= {len(free)}")
    if bays and k and uw / k < (bay_width(ww) + ww) / 2 + 0.2:
        errs.append(f"bay windows {bay_width(ww):.1f} m wide do not fit between window columns {uw / k:.1f} m apart; "
                    f"use fewer windows_per_floor or narrower windows")
    return {"unit_width": uw, "unit_centres": ucs, "doors": doors, "garages": garages, "garage_width": gw,
            "porches": porches, "bays": bay_xs}, errs


def ground_front_levels(gfh, door_h, steps, porch, storefront, sign_band, canopy):
    """Heights (above the ground floor's base) of the raised floor, door top, shop-window top, canopy and sign band."""
    rise = steps * STEP_RISE
    door_base = rise if steps else (0.15 if porch else 0.0)
    door_top = door_base + door_h
    glass_top = gfh - (1.3 if sign_band else 0.5)
    under = max(glass_top if storefront else 0.0, door_top) + 0.05
    canopy_z = (under, under + 0.25) if canopy else None
    band = (under + (0.25 if canopy else 0.0), gfh - 0.1) if sign_band else None
    return {"rise": rise, "door_base": door_base, "door_top": door_top, "glass_top": glass_top,
            "canopy": canopy_z, "band": band}


# ------------------------------------------------------------------ one mass
def build_mass(b, m, stats):
    i, cx, cy, w, d = m["index"], m["x"], m["y"], m["width"], m["depth"]
    z0, top = m["base_z"], m["wall_top"]
    f = m["facade"]
    n, ww, wh, sill = f["windows_per_floor"], f["window_width"], f["window_height"], f["window_sill_height"]
    front, back = cy - d / 2, cy + d / 2
    units = m.get("units", 1)
    porch = m.get("porch")
    plan, _ = front_plan(cx, w, units, n, ww, m["has_door"], m["door_width"], m.get("door_position", "centre"),
                         m.get("garage_door", False), porch["width_fraction"] if porch else None, m.get("bay_windows", 0))
    lv = ground_front_levels(m["floor_heights"][0], m["door_height"], m.get("front_steps", 0), porch is not None,
                             f["storefront"], f.get("sign_band", False), f.get("canopy", False))
    bay_floors = bay_rows(m, plan)

    b.box(f"m{i}_body", (cx, cy, (z0 + top) / 2), (w, d, top - z0), "wall")

    if units == 1:
        xs = [cx + u for u in centers(w, n)] if n else []
    else:
        xs = [uc + u for uc in plan["unit_centres"] for u in centers(plan["unit_width"], n // units)] if n else []
    ys = [cy + v for v in centers(d, m["side_windows"])] if n else []

    for k, (zb, fh) in enumerate(zip(m["floor_bottoms"], m["floor_heights"])):
        zc = zb + sill + wh / 2
        front_floor(b, m, plan, lv, xs, w, k, zb, fh, bay_floors, stats, back=back)
        for y in ys:
            for s in (-1, 1):
                b.box(f"m{i}_ws_{k}_{s}_{y:.2f}", (cx + s * (w / 2 + PROTRUDE), y, zc), (0.1, ww, wh), "window")
                stats["windows"] += 1

    dh = m["door_height"]
    for j, dx in enumerate(plan["doors"]):
        name = f"m{i}_door" if j == 0 else f"m{i}_door_{j}"
        b.box(name, (dx, front - PROTRUDE - 0.01, lv["door_base"] + dh / 2), (m["door_width"], 0.12, dh), "door")
    for j, gx in enumerate(plan["garages"]):
        gh = min(GARAGE_HEIGHT, m["floor_heights"][0] - 0.4)
        b.box(f"m{i}_garage_{j}", (gx, front - PROTRUDE - 0.01, gh / 2), (plan["garage_width"], 0.12, gh), "door")
        stats["garage_doors"] = stats.get("garage_doors", 0) + 1
    if m["is_ground"]:
        build_entrances(b, m, plan, lv, stats)
    for j, bx in enumerate(plan["bays"]):
        build_bay(b, m, bx, j, bay_floors, stats)
    if m.get("portico") and plan["doors"]:
        build_portico(b, m, plan, lv, w, cx, stats)
    if m.get("colonnade"):
        build_colonnade(b, m, w, cx, stats)

    # facade articulation
    if f["floor_bands"]:
        for k, zb in enumerate(m["floor_bottoms"][1:], start=1):
            b.box(f"m{i}_band_{k}", (cx, cy, zb), (w + 0.16, d + 0.16, 0.15), "trim")
    if f["pilasters"] and n:
        for k in range(n + 1):
            x = cx - w / 2 + k * w / n
            for yface, s in ((front, -1), (back, 1)):
                zb = z0
                if s == -1 and any(abs(x - dx) < m["door_width"] / 2 + 0.2 for dx in plan["doors"]):
                    zb = lv["door_top"] + 0.3  # start above the door instead of crossing it
                b.box(f"m{i}_pil_{k}_{s}", (x, yface + s * 0.06, (zb + top) / 2), (0.4, 0.12, top - zb), "trim")
    if units > 1:   # the line between neighbouring units, front and back
        for j in range(1, units):
            x = cx - w / 2 + j * plan["unit_width"]
            for yface, s in ((front, -1), (back, 1)):
                b.box(f"m{i}_unit_{j}_{s}", (x, yface + s * 0.05, (z0 + top) / 2), (0.25, 0.1, top - z0), "trim")
    if lv["band"] and m["is_ground"] and f["storefront"]:
        za, zt = (z0 + v for v in lv["band"])
        b.box(f"m{i}_sign", (cx, front - 0.08, (za + zt) / 2), (w, 0.16, zt - za), "trim")
    if lv["canopy"] and m["is_ground"]:
        za, zt = (z0 + v for v in lv["canopy"])
        cd = min(3.0, max(1.5, 0.15 * d))
        b.box(f"m{i}_canopy", (cx, front - cd / 2, (za + zt) / 2), (w, cd, zt - za), "trim")
        stats["canopies"] = stats.get("canopies", 0) + 1
    if f["cornice"]:
        b.box(f"m{i}_cornice", (cx, cy, top - 0.175), (w + 0.5, d + 0.5, 0.35), "trim")

    build_roof(b, m, stats)


def front_floor(b, m, plan, lv, xs, w, k, zb, fh, bay_floors, stats, back=None):
    """One storey of the front (the edge y = y - depth / 2, w long): windows, shop windows or glazing,
    balconies, and (when back is given) the matching window on the back wall at y = back."""
    i, f = m["index"], m["facade"]
    n, ww, wh, sill = f["windows_per_floor"], f["window_width"], f["window_height"], f["window_sill_height"]
    front = m["y"] - m["depth"] / 2
    door_half = m["door_width"] / 2 + 0.3
    gar_half = plan["garage_width"] / 2 + 0.3
    zc = zb + sill + wh / 2
    shop = k == 0 and m["is_ground"] and f["storefront"]
    glazed = f.get("curtain_wall", False) and not shop
    if glazed:
        build_curtain_floor(b, m, plan, k, zb, fh, stats)
    for x in xs:
        on_door = k == 0 and m["is_ground"] and (any(abs(x - dx) - ww / 2 < door_half for dx in plan["doors"])
                                                 or any(abs(x - gx) - ww / 2 < gar_half for gx in plan["garages"]))
        on_bay = k in bay_floors and any(abs(x - bx) < 1e-6 for bx in plan["bays"])
        if shop:
            gw, gh = 0.85 * w / n, (lv["glass_top"] - 0.4 if f.get("sign_band") else fh - 0.9)
            # cut the shop window around the doors instead of dropping it
            pieces = [(x - gw / 2, x + gw / 2)]
            for dx in plan["doors"]:
                lo, hi = dx - door_half, dx + door_half
                pieces = [(a, min(c, lo)) for a, c in pieces if a < lo] + [(max(a, hi), c) for a, c in pieces if c > hi]
            for a, c in pieces:
                if c - a >= 0.6:
                    b.box(f"m{i}_shop_{a:.2f}", ((a + c) / 2, front - PROTRUDE, 0.4 + gh / 2 + zb), (c - a, 0.1, gh), "window")
                    stats["windows"] += 1
        elif not on_door and not on_bay and not glazed:
            b.box(f"m{i}_wf_{k}_{x:.2f}", (x, front - PROTRUDE, zc), (ww, 0.1, wh), "window")
            stats["windows"] += 1
        if k > 0 and m["has_balconies"] and not on_bay:
            bd, bw = m["balcony_depth"], ww + 0.4
            rz = zb + 0.15 + 0.45
            b.box(f"m{i}_balc_{k}_{x:.2f}", (x, front - bd / 2, zb + 0.075), (bw, bd, 0.15), "wall")
            b.box(f"m{i}_rail_{k}_{x:.2f}", (x, front - bd + 0.03, rz), (bw, 0.05, 0.9), "railing")
            for s in (-1, 1):
                b.box(f"m{i}_rail_{k}_{x:.2f}_{s}", (x + s * (bw / 2 - 0.025), front - bd / 2, rz),
                      (0.05, bd, 0.9), "railing")
            stats["balconies"] += 1
        if back is not None:
            b.box(f"m{i}_wb_{k}_{x:.2f}", (x, back + PROTRUDE, zc), (ww, 0.1, wh), "window")
            stats["windows"] += 1


def build_curtain_floor(b, m, plan, k, zb, fh, stats):
    """One storey of a glazed front: a glass panel per unit, framed by the wall, with mullions."""
    i, cy, d = m["index"], m["y"], m["depth"]
    front = cy - d / 2
    uw = plan["unit_width"]
    for j, uc in enumerate(plan["unit_centres"]):
        pw = uw - 0.6
        b.box(f"m{i}_cw_{k}_{j}", (uc, front - PROTRUDE, zb + fh / 2), (pw, 0.1, fh - 0.4), "window")
        stats["windows"] += 1
        nm = max(1, round(pw / 1.8))
        for q in range(1, nm):
            x = uc - pw / 2 + q * pw / nm
            b.box(f"m{i}_mul_{k}_{j}_{q}", (x, front - PROTRUDE - 0.06, zb + fh / 2), (0.1, 0.06, fh - 0.4), "trim")


def build_entrances(b, m, plan, lv, stats):
    """Porches and front steps in front of each door."""
    i, cy, d = m["index"], m["y"], m["depth"]
    front = cy - d / 2
    porch, rise, nst = m.get("porch"), lv["rise"], m.get("front_steps", 0)
    if m.get("portico"):
        return                       # the portico builds its own raised floor and steps
    for j, dx in enumerate(plan["doors"]):
        if porch:
            a, c = plan["porches"][j]
            pd, deck = porch["depth"], lv["door_base"]
            b.box(f"m{i}_porch_{j}", ((a + c) / 2, front - pd / 2, deck / 2), (c - a, pd, deck), "trim")
            z_hi = m["floor_heights"][0] - 0.1
            drop = max(0.0, min(0.2 * pd, z_hi - lv["door_top"] - 0.35))
            z_lo, t = z_hi - drop, 0.15
            y_out = front - pd - 0.2
            verts = [(a - 0.1, y_out, z_lo), (c + 0.1, y_out, z_lo), (c + 0.1, front, z_hi), (a - 0.1, front, z_hi),
                     (a - 0.1, y_out, z_lo + t), (c + 0.1, y_out, z_lo + t), (c + 0.1, front, z_hi + t), (a - 0.1, front, z_hi + t)]
            b.poly(f"m{i}_porch_roof_{j}", verts, _BOX_FACES, "roof")
            npost = porch["posts"]
            for q in range(npost):
                px = a + 0.15 + q * (c - a - 0.3) / (npost - 1)
                b.box(f"m{i}_post_{j}_{q}", (px, front - pd + 0.15, (deck + z_lo) / 2), (0.2, 0.2, z_lo - deck), "trim")
            stats["porches"] = stats.get("porches", 0) + 1
            y_land, width = front - pd, c - a
        elif nst:
            b.box(f"m{i}_stoop_{j}", (dx, front - 0.5, rise / 2), (m["door_width"] + 0.8, 1.0, rise), "trim")
            y_land, width = front - 1.0, m["door_width"] + 0.8
        else:
            continue
        sw = min(width, m["door_width"] + 0.8)
        for q in range(1, nst):
            h = rise - q * STEP_RISE
            b.box(f"m{i}_step_{j}_{q}", (dx, y_land - (q - 0.5) * STEP_TREAD, h / 2), (sw, STEP_TREAD, h), "trim")
        stats["steps"] = stats.get("steps", 0) + max(0, nst - 1)


def bay_rows(m, plan):
    """The storeys a mass's bay windows span: the ground floor only, or every storey (bay_full_height),
    starting from bay_start_floor for an oriel that begins on an upper storey."""
    if not plan["bays"]:
        return range(0)
    start = m.get("bay_start_floor") or 0
    return range(start, len(m["floor_heights"]) if m.get("bay_full_height") else start + 1)


def _bay_span(m, rows):
    zb0 = m["floor_bottoms"][rows.start]
    k = rows.stop - 1
    return zb0, m["floor_bottoms"][k] + m["floor_heights"][k] - 0.25


def build_bay(b, m, bx, j, rows, stats):
    """A bay window standing out from the front wall over the storeys in rows: angled (45-degree sides,
    the default), box (square sides) or round (a half-octagon). An oriel (bay_start_floor > 0) starts
    on an upper storey and stands on a corbel."""
    shape = m.get("bay_shape") or "angled"
    if shape == "angled":
        _angled_bay(b, m, bx, j, rows, stats)
    else:
        _shaped_bay(b, m, bx, j, rows, shape, stats)
    if rows.start > 0:              # oriel: a stepped corbel under it
        i, front = m["index"], m["y"] - m["depth"] / 2
        hb, z = bay_width(m["facade"]["window_width"]) / 2, m["floor_bottoms"][rows.start]
        for q, (inset, depth) in enumerate(((0.0, BAY_PROJECT), (0.25, 0.5 * BAY_PROJECT))):
            b.box(f"m{i}_corbel_{j}_{q}", (bx, front - depth / 2, z - 0.2 * q - 0.1), (2 * (hb - inset), depth, 0.2), "trim")
    stats["bay_windows"] = stats.get("bay_windows", 0) + 1


def _shaped_bay(b, m, bx, j, rows, shape, stats):
    i, f = m["index"], m["facade"]
    ww, wh, sill = f["window_width"], f["window_height"], f["window_sill_height"]
    front, p = m["y"] - m["depth"] / 2, BAY_PROJECT
    hb = bay_width(ww) / 2
    if shape == "box":
        outline = [(bx - hb, front + 0.01), (bx - hb, front - p), (bx + hb, front - p), (bx + hb, front + 0.01)]
    else:                           # round: half an octagon, as deep as a third of its width
        depth = max(p, 0.6 * hb)
        outline = [(bx - hb, front + 0.01)] + [(bx - hb * math.cos(math.pi * q / 4), front - depth * math.sin(math.pi * q / 4))
                                               for q in range(1, 4)] + [(bx + hb, front + 0.01)]
    zb0, z1 = _bay_span(m, rows)
    b.extrude(f"m{i}_bay_{j}", outline, zb0, z1, "wall")
    b.extrude(f"m{i}_bay_cap_{j}", fp.offset(outline, 0.1), z1, z1 + 0.15, "trim")
    faces = [(outline[q], outline[q + 1]) for q in range(len(outline) - 1)]
    for k in rows:
        zc = m["floor_bottoms"][k] + sill + wh / 2
        for q, (a, c) in enumerate(faces):
            ln = math.hypot(c[0] - a[0], c[1] - a[1])
            width = min(ww, 0.7 * ln)
            if width < 0.3:
                continue
            b.panel(f"m{i}_bayw_{j}_{k}_{q}", a, c, ln / 2, width, zc - wh / 2, zc + wh / 2,
                    PROTRUDE - 0.05, PROTRUDE + 0.05, "window")
            stats["windows"] += 1


# ------------------------------------------------------------ porticos and colonnades
def column_size(height):
    """Column diameter for a column this tall (about a tenth of its height, 0.35-1.0 m)."""
    return min(max(0.1 * height, 0.35), 1.0)


def build_column(b, name, x, y, z0, z1, style):
    """One column: a square pier, a round (8-sided) shaft, or a classical 12-sided shaft on a square
    base under a square capital."""
    dia = column_size(z1 - z0)
    if style == "square":
        b.box(name, (x, y, (z0 + z1) / 2), (dia, dia, z1 - z0), "trim")
        return
    sides, r = (12, 0.45 * dia) if style == "classical" else (8, 0.5 * dia)
    ring = [(x + r * math.cos(2 * math.pi * (q + 0.5) / sides), y + r * math.sin(2 * math.pi * (q + 0.5) / sides))
            for q in range(sides)]
    if style == "classical":
        cap = 0.08 * (z1 - z0)
        b.box(name + "_base", (x, y, z0 + cap / 2), (1.3 * dia, 1.3 * dia, cap), "trim")
        b.box(name + "_capital", (x, y, z1 - cap / 2), (1.3 * dia, 1.3 * dia, cap), "trim")
        z0, z1 = z0 + cap, z1 - cap
    b.extrude(name, ring, z0, z1, "trim")


def portico_plan(m, door_x, front_len, front_cx):
    """(x0, x1, column xs, column height, entablature z) of a portico centred on the door, kept on the front."""
    pt = m["portico"]
    lo, hi = front_cx - front_len / 2 + 0.1, front_cx + front_len / 2 - 0.1
    pw = min(pt["width_fraction"] * front_len, hi - lo)
    x0 = min(max(door_x - pw / 2, lo), hi - pw)
    top = m["floor_bottoms"][pt["storeys"] - 1] + m["floor_heights"][pt["storeys"] - 1]
    ent = 0.6
    dia = column_size(top - ent - m["floor_bottoms"][0])
    xs = [x0 + dia / 2 + 0.1 + q * (pw - dia - 0.2) / (pt["columns"] - 1) for q in range(pt["columns"])]
    return x0, x0 + pw, xs, top - ent, ent


def build_portico(b, m, plan, lv, front_len, front_cx, stats):
    """A portico in front of the door: a row of columns carrying an entablature, under a pediment (a low
    triangular gable facing the front) or a flat top, on a raised floor with steps across its width."""
    i, pt = m["index"], m["portico"]
    front = m["y"] - m["depth"] / 2
    x0, x1, xs, z_ent, ent = portico_plan(m, plan["doors"][0], front_len, front_cx)
    pd, deck = pt["depth"], max(lv["door_base"], 0.15)
    dia = column_size(z_ent - deck)
    y_col = front - pd + dia / 2 + 0.1
    b.box(f"m{i}_portico_floor", ((x0 + x1) / 2, front - pd / 2, deck / 2), (x1 - x0, pd, deck), "trim")
    for q, x in enumerate(xs):
        build_column(b, f"m{i}_col_{q}", x, y_col, deck, z_ent, pt["style"])
    b.box(f"m{i}_entablature", ((x0 + x1) / 2, front - pd / 2 - 0.05, z_ent + ent / 2), (x1 - x0, pd + 0.1, ent), "trim")
    if pt["pediment"]:
        z, h, yo = z_ent + ent, 0.22 * (x1 - x0), front - pd - 0.05
        verts = [(x0, yo, z), (x1, yo, z), ((x0 + x1) / 2, yo, z + h), (x0, front, z), (x1, front, z), ((x0 + x1) / 2, front, z + h)]
        b.poly(f"m{i}_pediment", verts, [(0, 1, 2), (3, 5, 4), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)], "trim")
    nst = m.get("front_steps", 0)
    for q in range(1, nst):           # steps across the portico's width, down from its raised floor
        h = lv["rise"] - q * STEP_RISE
        b.box(f"m{i}_pstep_{q}", ((x0 + x1) / 2, front - pd - (q - 0.5) * STEP_TREAD, h / 2), (x1 - x0, STEP_TREAD, h), "trim")
    stats["steps"] = stats.get("steps", 0) + max(0, nst - 1)
    stats["porticos"] = stats.get("porticos", 0) + 1


COLONNADE_DEPTH, COLONNADE_BAY = 2.6, 3.2


def build_colonnade(b, m, front_len, front_cx, stats):
    """A covered walk along the whole ground-floor front: columns about COLONNADE_BAY metres apart
    carrying a slab, COLONNADE_DEPTH deep (an arcade without arches)."""
    i = m["index"]
    front = m["y"] - m["depth"] / 2
    gfh = m["floor_heights"][0]
    slab = 0.4
    n = max(2, round(front_len / COLONNADE_BAY) + 1)
    dia = column_size(gfh - slab)
    x0 = front_cx - front_len / 2
    y_col = front - COLONNADE_DEPTH + dia / 2 + 0.05
    for q in range(n):
        x = x0 + dia / 2 + 0.05 + q * (front_len - dia - 0.1) / (n - 1)
        build_column(b, f"m{i}_arc_{q}", x, y_col, m["floor_bottoms"][0], gfh - slab, m["colonnade"])
    b.box(f"m{i}_arcade", (front_cx, front - COLONNADE_DEPTH / 2, gfh - slab / 2), (front_len, COLONNADE_DEPTH, slab), "trim")
    stats["colonnades"] = stats.get("colonnades", 0) + 1


def _angled_bay(b, m, bx, j, rows, stats):
    """An angled bay window: a three-sided box standing out from the front wall, glazed on all three sides."""
    i, cy, d = m["index"], m["y"], m["depth"]
    f = m["facade"]
    ww, wh, sill = f["window_width"], f["window_height"], f["window_sill_height"]
    front, p = cy - d / 2, BAY_PROJECT
    hb, hf = bay_width(ww) / 2, (ww + 0.3) / 2
    zb0, z1 = _bay_span(m, rows)
    outline = [(bx - hb, front + 0.01), (bx - hf, front - p), (bx + hf, front - p), (bx + hb, front + 0.01)]
    b.prism(f"m{i}_bay_{j}", outline, zb0, z1, "wall")
    cap = [(bx - hb - 0.12, front + 0.01), (bx - hf - 0.05, front - p - 0.12), (bx + hf + 0.05, front - p - 0.12),
           (bx + hb + 0.12, front + 0.01)]
    b.prism(f"m{i}_bay_cap_{j}", cap, z1, z1 + 0.15, "trim")
    side = math.hypot(hb - hf, p)
    for k in rows:
        zc = m["floor_bottoms"][k] + sill + wh / 2
        b.box(f"m{i}_bayw_{j}_{k}", (bx, front - p - PROTRUDE, zc), (ww, 0.1, wh), "window")
        for s in (-1, 1):
            # a thin glass panel on each 45-degree side, centred on that face and standing just proud of it
            mx, my = bx + s * (hb + hf) / 2, front - p / 2
            nx, ny = s * p / side, -(hb - hf) / side          # outward normal of the side face
            tx, ty = (hb - hf) / side, s * p / side           # along the face (unit vector)
            half = 0.3 * side
            o0, o1 = PROTRUDE - 0.02, PROTRUDE + 0.05
            pts = [(mx - tx * half + nx * o0, my - ty * half + ny * o0), (mx + tx * half + nx * o0, my + ty * half + ny * o0),
                   (mx + tx * half + nx * o1, my + ty * half + ny * o1), (mx - tx * half + nx * o1, my - ty * half + ny * o1)]
            b.prism(f"m{i}_bayw_{j}_{k}_{s}", pts, zc - wh / 2, zc + wh / 2, "window")
        stats["windows"] += 3



# ------------------------------------------------------------------ roofs
def build_roof(b, m, stats):
    i, cx, cy, w, d = m["index"], m["x"], m["y"], m["width"], m["depth"]
    z0, r = m["wall_top"], m["roof"]
    h, t = r["height"], r["type"]

    if t == "flat":
        ph, th = r["parapet_height"], 0.25
        if ph > 0:
            zc = z0 + ph / 2
            b.box(f"m{i}_par_f", (cx, cy - d / 2 + th / 2, zc), (w, th, ph), "wall")
            b.box(f"m{i}_par_b", (cx, cy + d / 2 - th / 2, zc), (w, th, ph), "wall")
            b.box(f"m{i}_par_l", (cx - w / 2 + th / 2, cy, zc), (th, d, ph), "wall")
            b.box(f"m{i}_par_r", (cx + w / 2 - th / 2, cy, zc), (th, d, ph), "wall")
        roof_top = z0 + ph
    elif t == "gable":
        along_x = r["ridge_axis"] == "x"
        U = (w if along_x else d) / 2 + 0.1         # half length along the ridge
        V = (d if along_x else w) / 2 + OVERHANG    # half span across the ridge
        local = [(-U, -V, z0), (U, -V, z0), (U, 0, z0 + h), (-U, 0, z0 + h), (-U, V, z0), (U, V, z0)]
        verts = [(cx + u, cy + v, z) if along_x else (cx + v, cy + u, z) for u, v, z in local]
        b.poly(f"m{i}_roof", verts, [(0, 1, 2, 3), (5, 4, 3, 2), (0, 3, 4), (1, 5, 2), (0, 4, 5, 1)], "roof")
        roof_top = z0 + h
    elif t == "hip":
        X, Y, rz = w / 2 + OVERHANG, d / 2 + OVERHANG, z0 + h
        c = [(cx - X, cy - Y, z0), (cx + X, cy - Y, z0), (cx + X, cy + Y, z0), (cx - X, cy + Y, z0)]
        if abs(X - Y) < 0.01:
            verts, faces = c + [(cx, cy, rz)], [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4), (0, 3, 2, 1)]
        elif X > Y:
            e = X - Y
            verts = c + [(cx - e, cy, rz), (cx + e, cy, rz)]
            faces = [(0, 1, 5, 4), (2, 3, 4, 5), (3, 0, 4), (1, 2, 5), (0, 3, 2, 1)]
        else:
            e = Y - X
            verts = c + [(cx, cy - e, rz), (cx, cy + e, rz)]
            faces = [(0, 1, 4), (2, 3, 5), (1, 2, 5, 4), (3, 0, 4, 5), (0, 3, 2, 1)]
        b.poly(f"m{i}_roof", verts, faces, "roof")
        roof_top = rz
    elif t in ("dome", "spire"):   # on a (near-square) rectangle: the same builders as shaped masses
        centred_roof(b, m, fp.outline(None, cx, cy, w, d))
        roof_top = z0 + h
    else:  # mansard: steep sides rising h, inset, flat top
        X, Y = w / 2 + 0.1, d / 2 + 0.1
        inset = min(0.25 * min(w, d), 2.0, h * 0.6)
        lo = [(cx - X, cy - Y, z0), (cx + X, cy - Y, z0), (cx + X, cy + Y, z0), (cx - X, cy + Y, z0)]
        hi = [(cx - X + inset, cy - Y + inset, z0 + h), (cx + X - inset, cy - Y + inset, z0 + h),
              (cx + X - inset, cy + Y - inset, z0 + h), (cx - X + inset, cy + Y - inset, z0 + h)]
        faces = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7), (0, 3, 2, 1)]
        b.poly(f"m{i}_roof", lo + hi, faces, "roof")
        roof_top = z0 + h

    if m["dormers"]:
        build_dormers(b, m, stats)
    for k, u in enumerate(centers(0.6 * w, m["chimneys"]) if m["chimneys"] else []):
        ch_top = roof_top + 1.0
        b.box(f"m{i}_chim_{k}", (cx + u, cy + 0.2 * d, (z0 + ch_top) / 2), (0.7, 0.7, ch_top - z0), "trim")
        stats["chimneys"] += 1
    if m["rooftop_units"]:
        s = max(1.0, min(3.5, 0.15 * min(w, d)))
        for k, u in enumerate(centers(0.6 * w, m["rooftop_units"])):
            b.box(f"m{i}_unit_{k}", (cx + u, cy + 0.15 * d, z0 + 0.7), (s, s, 1.4), "trim")
            stats["rooftop_units"] += 1


def build_dormers(b, m, stats):
    """Shed dormers on the roof slope that faces the viewer (front, or +x for side-facing gables)."""
    i, cx, cy, w, d = m["index"], m["x"], m["y"], m["width"], m["depth"]
    z0, r, nd = m["wall_top"], m["roof"], m["dormers"]
    h, t = r["height"], r["type"]
    facing_x = t == "gable" and r["ridge_axis"] == "y"
    if t == "gable":
        half_span = (w if facing_x else d) / 2 + OVERHANG
        run, along = half_span, (d if facing_x else w)
    elif t == "hip":
        X, Y = w / 2 + OVERHANG, d / 2 + OVERHANG
        run, half_span = min(X, Y), Y
        along = 2 * X
    else:  # mansard
        run, half_span = min(0.25 * min(w, d), 2.0, h * 0.6), d / 2 + 0.1
        along = w
    s = 0.45 * run                      # distance up the slope from the eave (in plan)
    zs = z0 + h * s / run               # roof height there
    usable = 0.8 * (along - (2 * s if t in ("hip", "mansard") else 0))
    dw = min(1.8, 0.7 * usable / nd)
    dh = max(0.5, min(1.4, 0.8 * (h - h * s / run)))
    depth = max(0.8, 0.6 * run)
    if dw < 0.4:
        return
    for k, u in enumerate(centers(usable, nd)):
        zc, size_h = zs - 0.2 + (dh + 0.2) / 2, dh + 0.2
        if facing_x:
            xf = cx + half_span - s
            b.box(f"m{i}_dorm_{k}", (xf - depth / 2, cy + u, zc), (depth, dw, size_h), "wall")
            b.box(f"m{i}_dwin_{k}", (xf + PROTRUDE, cy + u, zc), (0.1, 0.6 * dw, 0.6 * dh), "window")
        else:
            yf = cy - half_span + s
            b.box(f"m{i}_dorm_{k}", (cx + u, yf + depth / 2, zc), (dw, depth, size_h), "wall")
            b.box(f"m{i}_dwin_{k}", (cx + u, yf - PROTRUDE, zc), (0.6 * dw, 0.1, 0.6 * dh), "window")
        stats["dormers"] += 1


# ------------------------------------------------------------ shaped masses
_NO_PLAN = {"unit_width": 0.0, "unit_centres": [], "doors": [], "garages": [], "garage_width": 0.0, "porches": [],
            "bays": []}


def _pts(v):
    return [tuple(p) for p in v] if v else None


def circle_window_facets(segments, n):
    """Facets of a circular mass that get a window: 2 n windows spread evenly round the circle (about n
    show in a front view), symmetric about the front facet (facet 0)."""
    picks = set()
    for t in range(2 * n):
        a = t * segments / (2 * n)
        o = math.floor(a + 0.5) if a <= segments / 2 else segments - math.floor(segments - a + 0.5)
        picks.add(o % segments)
    return sorted(picks)


def shaped_wall_windows(m):
    """[(p, q, length, count)] for every wall of a shaped mass except its straight front (which front_floor
    builds like a rectangle's front): its other outer edges and the walls round a courtyard. Each wall
    gets windows in proportion to its length, at the front's density, as many as fit."""
    f = m["facade"]
    n, ww = f["windows_per_floor"], f["window_width"]
    if not n:
        return []
    outline, court, run = _pts(m["outline"]), _pts(m.get("court")), m.get("front_run")
    es = fp.edges(outline)
    if m["shape"]["kind"] == "circle":
        return [(es[j][0], es[j][1], es[j][2], 1) for j in circle_window_facets(len(es), n)]
    density = n / (run[1] - run[0]) if run else n / m["width"]
    fe = fp.front_edge(outline) if run else None
    walls = [e for k, e in enumerate(es) if k != fe]
    if court:
        walls += fp.edges(court[::-1])       # clockwise, so each wall's right-hand normal points into the court
    out = []
    for p, q, ln, (nx, ny) in walls:
        if m.get("party_walls") and abs(nx) > 0.7:
            continue
        cnt = min(round(density * ln), math.floor(0.85 * ln / ww + 1e-9))
        if cnt > 0:
            out.append((p, q, ln, cnt))
    return out


def build_shaped_mass(b, m, stats):
    """A mass with a non-rectangular outline (pba/footprint.py): chamfered or rounded corners, a regular
    polygon, a circle, or a courtyard. The straight front edge (when there is one) carries the door,
    shop windows, porch, steps, bays, balconies and canopy exactly as on a rectangle's front; every other
    wall gets windows at the same density."""
    i, cx, cy, w, d = m["index"], m["x"], m["y"], m["width"], m["depth"]
    z0, top = m["base_z"], m["wall_top"]
    f = m["facade"]
    n, ww, wh, sill = f["windows_per_floor"], f["window_width"], f["window_height"], f["window_sill_height"]
    outline, court, run = _pts(m["outline"]), _pts(m.get("court")), m.get("front_run")
    front = cy - d / 2
    units = m.get("units", 1)
    porch = m.get("porch")
    b.extrude(f"m{i}_body", outline, z0, top, "wall", hole=court)

    if run:
        fcx, L = (run[0] + run[1]) / 2, run[1] - run[0]
        plan, _ = front_plan(fcx, L, units, n, ww, m["has_door"], m["door_width"], m.get("door_position", "centre"),
                             m.get("garage_door", False), porch["width_fraction"] if porch else None, m.get("bay_windows", 0))
    else:
        fcx, L, plan = cx, 0.0, _NO_PLAN
    lv = ground_front_levels(m["floor_heights"][0], m["door_height"], m.get("front_steps", 0), porch is not None,
                             f["storefront"], f.get("sign_band", False), f.get("canopy", False))
    bay_floors = bay_rows(m, plan)
    if not run or not n:
        xs = []
    elif units == 1:
        xs = [fcx + u for u in centers(L, n)]
    else:
        xs = [uc + u for uc in plan["unit_centres"] for u in centers(plan["unit_width"], n // units)]
    walls = shaped_wall_windows(m)

    for k, (zb, fh) in enumerate(zip(m["floor_bottoms"], m["floor_heights"])):
        zc = zb + sill + wh / 2
        if run:
            front_floor(b, m, plan, lv, xs, L, k, zb, fh, bay_floors, stats)
        for j, (p, q, ln, cnt) in enumerate(walls):
            for t in centers(ln, cnt, 0.0):
                b.panel(f"m{i}_we_{k}_{j}_{t:.2f}", p, q, t, ww, zc - wh / 2, zc + wh / 2,
                        PROTRUDE - 0.05, PROTRUDE + 0.05, "window")
                stats["windows"] += 1

    if run:
        dh = m["door_height"]
        for j, dx in enumerate(plan["doors"]):
            name = f"m{i}_door" if j == 0 else f"m{i}_door_{j}"
            b.box(name, (dx, front - PROTRUDE - 0.01, lv["door_base"] + dh / 2), (m["door_width"], 0.12, dh), "door")
        for j, gx in enumerate(plan["garages"]):
            gh = min(GARAGE_HEIGHT, m["floor_heights"][0] - 0.4)
            b.box(f"m{i}_garage_{j}", (gx, front - PROTRUDE - 0.01, gh / 2), (plan["garage_width"], 0.12, gh), "door")
            stats["garage_doors"] = stats.get("garage_doors", 0) + 1
        if m["is_ground"]:
            build_entrances(b, m, plan, lv, stats)
        for j, bx in enumerate(plan["bays"]):
            build_bay(b, m, bx, j, bay_floors, stats)
        if m.get("portico") and plan["doors"]:
            build_portico(b, m, plan, lv, L, fcx, stats)
        if m.get("colonnade"):
            build_colonnade(b, m, L, fcx, stats)

    # facade articulation, following the outline (and the court)
    def ring(name, out, z_lo, z_hi, mat):
        b.extrude(name, fp.offset(outline, out), z_lo, z_hi, mat, hole=fp.offset(court, -out) if court else None)

    if f["floor_bands"]:
        for k, zb in enumerate(m["floor_bottoms"][1:], start=1):
            ring(f"m{i}_band_{k}", 0.08, zb - 0.075, zb + 0.075, "trim")
    if f["pilasters"] and n:
        if run:
            for k in range(n + 1):
                x = fcx - L / 2 + k * L / n
                zb = z0
                if any(abs(x - dx) < m["door_width"] / 2 + 0.2 for dx in plan["doors"]):
                    zb = lv["door_top"] + 0.3
                b.box(f"m{i}_pil_{k}", (x, front - 0.06, (zb + top) / 2), (0.4, 0.12, top - zb), "trim")
        for j, (p, q, ln, cnt) in enumerate(walls):
            if m["shape"]["kind"] == "circle":
                continue                       # facets are too narrow for strips between bays
            for k in range(cnt + 1):
                t = min(max(k * ln / cnt, 0.2), ln - 0.2)
                b.panel(f"m{i}_pil_{j}_{k}", p, q, t, 0.4, z0, top, 0.0, 0.12, "trim")
    if run and units > 1:
        for j in range(1, units):
            x = fcx - L / 2 + j * plan["unit_width"]
            b.box(f"m{i}_unit_{j}", (x, front - 0.05, (z0 + top) / 2), (0.25, 0.1, top - z0), "trim")
    if run and lv["band"] and m["is_ground"] and f["storefront"]:
        za, zt = (z0 + v for v in lv["band"])
        b.box(f"m{i}_sign", (fcx, front - 0.08, (za + zt) / 2), (L, 0.16, zt - za), "trim")
    if run and lv["canopy"] and m["is_ground"]:
        za, zt = (z0 + v for v in lv["canopy"])
        cd = min(3.0, max(1.5, 0.15 * d))
        b.box(f"m{i}_canopy", (fcx, front - cd / 2, (za + zt) / 2), (L, cd, zt - za), "trim")
        stats["canopies"] = stats.get("canopies", 0) + 1
    if f["cornice"]:
        ring(f"m{i}_cornice", 0.25, top - 0.35, top, "trim")

    build_shaped_roof(b, m, outline, court, stats)



# ------------------------------------------------------------ roofs on any convex outline
DOME_RINGS = 8


def _clip(poly, a, b, c, eps=1e-9):
    """Keep the part of a convex polygon where a x + b y + c <= 0 (Sutherland-Hodgman, one half-plane)."""
    out = []
    n = len(poly)
    for k in range(n):
        p, q = poly[k], poly[(k + 1) % n]
        fp_, fq = a * p[0] + b * p[1] + c, a * q[0] + b * q[1] + c
        if fp_ <= eps:
            out.append(p)
        if (fp_ < -eps and fq > eps) or (fp_ > eps and fq < -eps):
            t = fp_ / (fp_ - fq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def hip_faces(eave):
    """The hip roof of a convex outline in which every eave rises at the same pitch: the straight skeleton.

    Over a convex outline the roof height at a point is proportional to its distance from the nearest eave
    line, so the face rising from eave i is the part of the outline closer to line i than to any other
    line: the outline clipped by one half-plane per other edge. Returns ([(edge, [(x, y), ...])], depth),
    where depth(i, p) is p's distance in from eave i; a regular polygon gives a pyramid."""
    lines = [(nx, ny, nx * p[0] + ny * p[1]) for p, q, ln, (nx, ny) in fp.edges(eave)]
    faces = []
    for i, (nxi, nyi, ci) in enumerate(lines):
        poly = list(eave)
        for j, (nxj, nyj, cj) in enumerate(lines):
            if j != i:          # keep depth_i <= depth_j, i.e. (n_j - n_i) . p + c_i - c_j <= 0
                poly = _clip(poly, nxj - nxi, nyj - nyi, ci - cj)
                if len(poly) < 3:
                    break
        if len(poly) >= 3 and fp.area(poly) > 1e-9:
            faces.append((i, poly))
    return faces, (lambda i, p: lines[i][2] - lines[i][0] * p[0] - lines[i][1] * p[1])


def _merge(points, tol=1e-6):
    """Index points, merging any closer than tol (shared skeleton nodes computed from different faces)."""
    uniq, index = [], []
    for p in points:
        for k, u in enumerate(uniq):
            if abs(u[0] - p[0]) <= tol and abs(u[1] - p[1]) <= tol:
                index.append(k)
                break
        else:
            index.append(len(uniq))
            uniq.append(p)
    return uniq, index


def convex_hip_roof(b, m, outline):
    """Hip roof over a convex shaped outline (chamfered or rounded corners, polygons, circles), with eaves
    OVERHANG out from the walls and its highest point roof.height above them."""
    i, z0, h = m["index"], m["wall_top"], m["roof"]["height"]
    eave = fp.offset(outline, OVERHANG)
    faces, depth = hip_faces(eave)
    top = max(depth(k, p) for k, poly in faces for p in poly)
    pts = [p for _, poly in faces for p in poly]
    uniq, index = _merge(pts)
    zs = [None] * len(uniq)
    flat_faces, at = [], 0
    for k, poly in faces:
        f = []
        for p in poly:
            v = index[at]
            at += 1
            if zs[v] is None:
                zs[v] = z0 + h * max(depth(k, p), 0.0) / top
            if not f or f[-1] != v:
                f.append(v)
        if len(f) > 1 and f[0] == f[-1]:
            f.pop()
        if len(set(f)) >= 3:
            flat_faces.append(tuple(f))
    eave_idx = [_merge(uniq + [p])[1][-1] for p in eave]
    assert max(eave_idx) < len(uniq), "every eave corner is a corner of its hip face"
    verts = [(x, y, z) for (x, y), z in zip(uniq, zs)]
    b.poly(f"m{i}_roof", verts, flat_faces + [tuple(reversed(eave_idx))], "roof")


def courtyard_hip_roof(b, m, outline, court):
    """A hip roof running round a courtyard: the ridge follows the middle of the ring of wings, with hips
    at the outer corners and valleys at the court's corners. The wings are all equally wide, so the ridge
    is the court grown by half a wing."""
    i, z0, h = m["index"], m["wall_top"], m["roof"]["height"]
    wing = fp.wing_width(m["shape"], m["width"], m["depth"])
    outer, inner, ridge = fp.offset(outline, OVERHANG), fp.offset(court, -OVERHANG), fp.offset(court, wing / 2)
    verts = [(x, y, z0) for x, y in outer] + [(x, y, z0) for x, y in inner] + [(x, y, z0 + h) for x, y in ridge]
    faces = []
    for k in range(4):
        k1 = (k + 1) % 4
        faces += [(k, k1, 8 + k1, 8 + k),                 # outer slope
                  (8 + k, 8 + k1, 4 + k1, 4 + k),         # slope down into the court
                  (k1, k, 4 + k, 4 + k1)]                 # underside of the eaves ring
    b.solid(f"m{i}_roof", verts, faces, "roof")


def dome_profile(kind, t):
    """(radius as a share of the base, height as a share of the rise) at parameter t in [0, 1)."""
    if kind == "onion":
        return (1.0 + 0.3 * math.sin(math.pi * min(t / 0.7, 1.0))) * (1.0 - t ** 2.2), t
    if kind == "pointed":
        return 1.0 - t ** 1.7, t
    a = t * math.pi / 2                                    # round: a quarter circle in profile
    return math.cos(a), math.sin(a)


def centred_roof(b, m, outline):
    """Roofs that rise to one point over the middle of the box: a dome (rings of the outline scaled down
    along a round, onion or pointed profile) or a spire (straight to the point: a cone over a circle, a
    pyramid over anything else)."""
    i, cx, cy, z0, r = m["index"], m["x"], m["y"], m["wall_top"], m["roof"]
    h = r["height"]
    eave = fp.offset(outline, 0.1 if r["type"] == "dome" else 0.15)
    n = len(eave)
    apex = (cx, cy, z0 + h)
    if r["type"] == "spire":
        b.poly(f"m{i}_roof", [(x, y, z0) for x, y in eave] + [apex],
               [tuple(range(n - 1, -1, -1))] + [(k, (k + 1) % n, n) for k in range(n)], "roof")
        return
    rings = [dome_profile(r.get("profile") or "round", j / DOME_RINGS) for j in range(DOME_RINGS)]
    verts = [(cx + s * (x - cx), cy + s * (y - cy), z0 + zf * h) for s, zf in rings for x, y in eave] + [apex]
    top = len(verts) - 1
    faces = [tuple(range(n - 1, -1, -1))]
    for j in range(DOME_RINGS - 1):
        a, c = j * n, (j + 1) * n
        faces += [(a + k, a + (k + 1) % n, c + (k + 1) % n, c + k) for k in range(n)]
    last = (DOME_RINGS - 1) * n
    faces += [(last + k, last + (k + 1) % n, top) for k in range(n)]
    b.solid(f"m{i}_roof", verts, faces, "roof")


def _roof_spot(outline, cx, cy, u, v, margin):
    """(cx + u, cy + v), pulled towards the centre until it lies `margin` inside the outline."""
    for _ in range(8):
        if fp.inside_convex(outline, (cx + u, cy + v), -margin):
            break
        u, v = 0.7 * u, 0.7 * v
    return cx + u, cy + v


def build_shaped_roof(b, m, outline, court, stats):
    """Roofs of shaped masses: flat (a parapet following the outline and the
    court), hip (on any convex outline, or round a courtyard), dome and spire. The validator rejects gable and
    mansard roofs on shaped masses."""
    i, cx, cy, w, d = m["index"], m["x"], m["y"], m["width"], m["depth"]
    z0, r = m["wall_top"], m["roof"]
    ph, th = r["parapet_height"], 0.25
    if r["type"] == "flat":
        if ph > 0:
            b.extrude(f"m{i}_par", outline, z0, z0 + ph, "wall", hole=fp.offset(outline, -th))
            if court:
                b.extrude(f"m{i}_par_court", fp.offset(court, th), z0, z0 + ph, "wall", hole=court)
        roof_top = z0 + ph
    elif r["type"] == "hip" and court:
        courtyard_hip_roof(b, m, outline, court)
        roof_top = z0 + r["height"]
    elif r["type"] == "hip":
        convex_hip_roof(b, m, outline)
        roof_top = z0 + r["height"]
    else:
        centred_roof(b, m, outline)
        roof_top = z0 + r["height"]
    if court:          # chimneys and rooftop units sit on the back wing, not over the court
        wing = fp.wing_width(m["shape"], w, d)
        yv, spread = d / 2 - wing / 2, 0.6 * w
    else:
        wing, yv, spread = None, 0.2 * d, 0.6 * w
    for k, u in enumerate(centers(spread, m["chimneys"]) if m["chimneys"] else []):
        x, y = _roof_spot(outline, cx, cy, u, yv, 0.6)
        ch_top = roof_top + 1.0
        b.box(f"m{i}_chim_{k}", (x, y, (z0 + ch_top) / 2), (0.7, 0.7, ch_top - z0), "trim")
        stats["chimneys"] += 1
    if m["rooftop_units"]:
        s = max(1.0, min(3.5, 0.15 * min(w, d)))
        if wing is not None:
            s = max(1.0, min(s, wing - 1.0))
        v = yv if court else 0.15 * d
        for k, u in enumerate(centers(spread, m["rooftop_units"])):
            x, y = _roof_spot(outline, cx, cy, u, v, s / 2 + th)
            b.box(f"m{i}_unit_{k}", (x, y, z0 + 0.7), (s, s, 1.4), "trim")
            stats["rooftop_units"] += 1


def build_building(payload):
    """Build every mass of a payload into one Geometry. Returns (geometry, stats)."""
    g = Geometry()
    stats = {"windows": 0, "balconies": 0, "dormers": 0, "chimneys": 0, "rooftop_units": 0}
    for m in payload["masses"]:
        side = m.get("facade_side", "front")
        if m.get("outline"):
            build_shaped_mass(g, m, stats)
        elif side == "front":
            build_mass(g, m, stats)
        else:
            build_turned_mass(g, m, side, stats)
    return g, stats


def build_turned_mass(g, m, side, stats):
    """A mass whose facade faces left (-x) or right (+x), e.g. a shopping-plaza wing facing its courtyard.
    It is built facing the front in its own frame (width and depth swapped), then turned a quarter."""
    r = m["roof"]
    local = {**m, "x": 0.0, "y": 0.0, "width": m["depth"], "depth": m["width"],
             "roof": {**r, "ridge_axis": "y" if r["ridge_axis"] == "x" else "x"}}
    t = Geometry()
    build_mass(t, local, stats)
    cx, cy = m["x"], m["y"]
    if side == "right":     # local -y (the facade's outward normal) becomes +x
        turn = lambda v: (cx - v[1], cy + v[0], v[2])
    else:                   # local -y becomes -x
        turn = lambda v: (cx + v[1], cy - v[0], v[2])
    base, f0 = len(g.verts), len(g.faces)
    g.verts += [turn(v) for v in t.verts]
    g.faces += [tuple(base + k for k in f) for f in t.faces]
    g.face_materials += t.face_materials
    g.parts += t.parts
    g.part_ranges += [(v0 + base, v1 + base, a + f0, b + f0) for v0, v1, a, b in t.part_ranges]
