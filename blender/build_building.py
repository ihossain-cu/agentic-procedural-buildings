"""Build and render a composite building inside Blender (runs in Blender's own Python).

Usage (headless):
    blender -b --factory-startup --python blender/build_building.py -- \
        --payload build.json --out-dir runs/abc --views front,three_quarter --resolution 512

Batch mode builds and renders many buildings in one Blender process (Blender's
startup dominates the cost of a render, so search over candidates uses this):
    ... -- --batch batch.json --views front --resolution 512
where batch.json is a list of {"payload": "<path>", "out_dir": "<path>"}.

The payload comes from BuildingSpec.build_payload(): it is already validated and
carries derived geometry (base heights, floor bottoms), so this script only
builds meshes. Writes <out-dir>/<view>.png (RGBA, transparent) and stats.json.
"""

import argparse
import json
import math
import os
import sys

import bmesh
import bpy
from mathutils import Vector

OVERHANG = 0.3
PROTRUDE = 0.03  # window and door panels stand this far proud of the wall


# --------------------------------------------------------------------------- utils
def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--payload")
    p.add_argument("--out-dir")
    p.add_argument("--batch")
    p.add_argument("--views", default="front")
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--engine", default="WORKBENCH", choices=["WORKBENCH", "EEVEE", "CYCLES"])
    p.add_argument("--save-blend", default=None)
    return p.parse_args(argv)


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_to_rgba(hex_color):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    return (srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b), 1.0)


def make_material(name, hex_color, roughness=0.8):
    rgba = hex_to_rgba(hex_color)
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = rgba  # Workbench
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:  # Eevee / Cycles
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
    return mat


class Builder:
    def __init__(self, coll, mats):
        self.coll, self.mats = coll, mats
        self.count = 0
        self.zmax = 0.0
        self.xy = [math.inf, -math.inf, math.inf, -math.inf]

    def _track(self, verts):
        for x, y, z in verts:
            self.xy = [min(self.xy[0], x), max(self.xy[1], x), min(self.xy[2], y), max(self.xy[3], y)]
            self.zmax = max(self.zmax, z)

    def _link(self, name, mesh, mat):
        obj = bpy.data.objects.new(name, mesh)
        obj.data.materials.append(self.mats[mat])
        self.coll.objects.link(obj)
        self.count += 1
        return obj

    def box(self, name, center, size, mat):
        cx, cy, cz = center
        sx, sy, sz = size
        self._track([(cx - sx / 2, cy - sy / 2, cz + sz / 2), (cx + sx / 2, cy + sy / 2, cz + sz / 2)])
        mesh = bpy.data.meshes.new(name)
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
        bmesh.ops.translate(bm, vec=Vector(center), verts=bm.verts)
        bm.to_mesh(mesh)
        bm.free()
        return self._link(name, mesh, mat)

    def poly(self, name, verts, faces, mat):
        self._track(verts)
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], faces)
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)  # consistent outward normals for shading
        bm.to_mesh(mesh)
        bm.free()
        return self._link(name, mesh, mat)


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


# ---------------------------------------------------------- camera / render
def make_camera(b, view):
    x0, x1, y0, y1 = b.xy
    top = b.zmax
    center = Vector(((x0 + x1) / 2, (y0 + y1) / 2, top / 2))
    cam_data = bpy.data.cameras.new(f"cam_{view}")
    cam = bpy.data.objects.new(f"cam_{view}", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    if view == "front":
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = max(x1 - x0, top) * 1.1
        cam.location = Vector((center.x, y0 - 50.0, center.z))
        cam.rotation_euler = (math.radians(90), 0.0, 0.0)
    elif view == "three_quarter":
        cam_data.lens = 50.0
        radius = math.sqrt(((x1 - x0) / 2) ** 2 + ((y1 - y0) / 2) ** 2 + (top / 2) ** 2)
        dist = radius / math.sin(cam_data.angle / 2) * 1.05
        az, el = math.radians(35), math.radians(15)
        direction = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
        cam.location = center + direction * dist
        cam.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
    else:
        raise ValueError(f"unknown view {view!r}")
    cam_data.clip_end = 2000.0
    return cam


def setup_render(scene, engine, res):
    if engine == "WORKBENCH":
        scene.render.engine = "BLENDER_WORKBENCH"
        shading = scene.display.shading
        shading.light = "STUDIO"
        shading.color_type = "MATERIAL"
        try:
            shading.show_cavity = True
        except AttributeError:
            pass
    elif engine == "EEVEE":
        for name in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
            try:
                scene.render.engine = name
                break
            except TypeError:
                continue
    else:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 64
    if engine != "WORKBENCH":
        sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
        sun.data.energy = 3.0
        sun.rotation_euler = (math.radians(50), 0, math.radians(30))
        scene.collection.objects.link(sun)
        world = bpy.data.worlds.new("world")
        world.color = (0.8, 0.8, 0.8)
        scene.world = world
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    try:
        scene.view_settings.view_transform = "Standard"
    except TypeError:
        pass


def run_one(payload_path, out_dir, views, resolution, engine, save_blend=None):
    with open(payload_path) as fh:
        payload = json.load(fh)
    os.makedirs(out_dir, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    coll = bpy.data.collections.new("building")
    scene.collection.children.link(coll)
    pal = payload["palette"]
    mats = {
        "wall": make_material("wall", pal["wall"]),
        "window": make_material("window", pal["window"], roughness=0.1),
        "roof": make_material("roof", pal["roof"]),
        "door": make_material("door", pal["door"]),
        "trim": make_material("trim", pal["trim"]),
        "railing": make_material("railing", "#2b2b2b", roughness=0.4),
    }
    b = Builder(coll, mats)
    stats = {"windows": 0, "balconies": 0, "dormers": 0, "chimneys": 0, "rooftop_units": 0}
    for m in payload["masses"]:
        build_mass(b, m, stats)

    setup_render(scene, engine, resolution)
    renders = {}
    for view in [v.strip() for v in views.split(",") if v.strip()]:
        scene.camera = make_camera(b, view)
        path = os.path.abspath(os.path.join(out_dir, f"{view}.png"))
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        renders[view] = path

    if save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(save_blend))

    x0, x1, y0, y1 = b.xy
    out = {
        "renders": renders,
        "objects": b.count,
        "vertices": sum(len(o.data.vertices) for o in coll.objects),
        "masses": len(payload["masses"]),
        **stats,
        "bbox_m": [round(x1 - x0, 2), round(y1 - y0, 2), round(b.zmax, 2)],
        "blender_version": bpy.app.version_string,
        "blend_file": os.path.abspath(save_blend) if save_blend else None,
    }
    with open(os.path.join(out_dir, "stats.json"), "w") as fh:
        json.dump(out, fh, indent=2)


def main():
    args = parse_args()
    if args.batch:
        with open(args.batch) as fh:
            jobs = json.load(fh)
        for job in jobs:
            try:
                run_one(job["payload"], job["out_dir"], args.views, args.resolution, args.engine)
            except Exception as exc:  # keep going; the missing stats.json marks the failure
                print(f"batch item failed: {job['out_dir']}: {exc}", file=sys.stderr)
    else:
        run_one(args.payload, args.out_dir, args.views, args.resolution, args.engine, args.save_blend)


if __name__ == "__main__":
    main()
