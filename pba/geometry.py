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


def transform_point(v, placement):
    """Rotate about the local origin by rotation_deg (counter-clockwise seen from above), then translate."""
    x, y, z = v
    a = math.radians(placement.get("rotation_deg", 0.0))
    ca, sa = math.cos(a), math.sin(a)
    return (placement.get("x", 0.0) + ca * x - sa * y, placement.get("y", 0.0) + sa * x + ca * y, z)


def centers(length, n, start=None):
    start = -length / 2 if start is None else start
    return [start + (j + 0.5) * length / n for j in range(n)]


# ------------------------------------------------------------------ one mass
def build_mass(b, m, stats):
    i, cx, cy, w, d = m["index"], m["x"], m["y"], m["width"], m["depth"]
    z0, top = m["base_z"], m["wall_top"]
    f = m["facade"]
    n, ww, wh, sill = f["windows_per_floor"], f["window_width"], f["window_height"], f["window_sill_height"]
    front, back = cy - d / 2, cy + d / 2

    b.box(f"m{i}_body", (cx, cy, (z0 + top) / 2), (w, d, top - z0), "wall")

    door_half = m["door_width"] / 2 + 0.3 if m["has_door"] else -1.0
    xs = [cx + u for u in centers(w, n)] if n else []
    ys = [cy + v for v in centers(d, m["side_windows"])] if n else []

    for k, (zb, fh) in enumerate(zip(m["floor_bottoms"], m["floor_heights"])):
        zc = zb + sill + wh / 2
        shop = k == 0 and m["is_ground"] and f["storefront"]
        for x in xs:
            on_door = k == 0 and m["is_ground"] and abs(x - cx) - ww / 2 < door_half
            if shop:
                gw, gh = 0.85 * w / n, fh - 0.9
                # cut the shop window around the door instead of dropping it
                pieces = [(x - gw / 2, x + gw / 2)]
                if door_half > 0:
                    lo, hi = cx - door_half, cx + door_half
                    pieces = [(a, min(c, lo)) for a, c in pieces if a < lo] + [(max(a, hi), c) for a, c in pieces if c > hi]
                for a, c in pieces:
                    if c - a >= 0.6:
                        b.box(f"m{i}_shop_{a:.2f}", ((a + c) / 2, front - PROTRUDE, 0.4 + gh / 2 + zb), (c - a, 0.1, gh), "window")
                        stats["windows"] += 1
            elif not on_door:
                b.box(f"m{i}_wf_{k}_{x:.2f}", (x, front - PROTRUDE, zc), (ww, 0.1, wh), "window")
                stats["windows"] += 1
            if k > 0 and m["has_balconies"]:
                bd, bw = m["balcony_depth"], ww + 0.4
                rz = zb + 0.15 + 0.45
                b.box(f"m{i}_balc_{k}_{x:.2f}", (x, front - bd / 2, zb + 0.075), (bw, bd, 0.15), "wall")
                b.box(f"m{i}_rail_{k}_{x:.2f}", (x, front - bd + 0.03, rz), (bw, 0.05, 0.9), "railing")
                for s in (-1, 1):
                    b.box(f"m{i}_rail_{k}_{x:.2f}_{s}", (x + s * (bw / 2 - 0.025), front - bd / 2, rz),
                          (0.05, bd, 0.9), "railing")
                stats["balconies"] += 1
            b.box(f"m{i}_wb_{k}_{x:.2f}", (x, back + PROTRUDE, zc), (ww, 0.1, wh), "window")
            stats["windows"] += 1
        for y in ys:
            for s in (-1, 1):
                b.box(f"m{i}_ws_{k}_{s}_{y:.2f}", (cx + s * (w / 2 + PROTRUDE), y, zc), (0.1, ww, wh), "window")
                stats["windows"] += 1

    if m["has_door"]:
        dh = m["door_height"]
        b.box(f"m{i}_door", (cx, front - PROTRUDE - 0.01, dh / 2), (m["door_width"], 0.12, dh), "door")

    # facade articulation
    if f["floor_bands"]:
        for k, zb in enumerate(m["floor_bottoms"][1:], start=1):
            b.box(f"m{i}_band_{k}", (cx, cy, zb), (w + 0.16, d + 0.16, 0.15), "trim")
    if f["pilasters"] and n:
        for k in range(n + 1):
            x = cx - w / 2 + k * w / n
            for yface, s in ((front, -1), (back, 1)):
                zb = z0
                if s == -1 and m["has_door"] and abs(x - cx) < m["door_width"] / 2 + 0.2:
                    zb = m["door_height"] + 0.3  # start above the door instead of crossing it
                b.box(f"m{i}_pil_{k}_{s}", (x, yface + s * 0.06, (zb + top) / 2), (0.4, 0.12, top - zb), "trim")
    if f["cornice"]:
        b.box(f"m{i}_cornice", (cx, cy, top - 0.175), (w + 0.5, d + 0.5, 0.35), "trim")

    build_roof(b, m, stats)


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


def build_building(payload):
    """Build every mass of a payload into one Geometry. Returns (geometry, stats)."""
    g = Geometry()
    stats = {"windows": 0, "balconies": 0, "dormers": 0, "chimneys": 0, "rooftop_units": 0}
    for m in payload["masses"]:
        build_mass(g, m, stats)
    return g, stats
