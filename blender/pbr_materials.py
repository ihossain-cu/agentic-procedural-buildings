"""Procedural PBR materials for raw meshes (runs in Blender's own Python).

The SAME file is in agentic-procedural-buildings, agentic-procedural-plants and agentic-procedural-urban
(blender/pbr_materials.py); tests check that the copies match. Change all three together.

A raw-mesh material is {"role", "color"} and optionally "pbr": {"pattern", "scale_m", "roughness",
"metallic", "accent", "weathering", "style"} (see pba/materials.py). make_material() always sets the
flat colour as the material's viewport colour, which is all Workbench reads, so Workbench renders (and
every measurement made from them) do not change. With "pbr", it also builds a node tree for Eevee and
Cycles: a pattern from the mesh's "UVMap" (in metres), a bump from the pattern, and weathering.

Per-instance variation: an object may carry the custom properties "tint" (an RGB offset, about +-0.05)
and "wear" (added to weathering). The shader reads them with Attribute nodes of type OBJECT, so linked
duplicates keep sharing one mesh. Objects without them get offset 0.
"""

import bpy

UV_NAME = "UVMap"
ROUGHNESS = {"window": 0.1, "bark": 0.9, "leaf": 0.6, "leaf_alt": 0.6}   # flat materials; others 0.8


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_to_rgba(hex_color):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    return (srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b), 1.0)


def set_uvs(mesh, uvs):
    """uvs: one [u, v] per face corner, parallel to the faces given to from_pydata (loop order)."""
    if not uvs:
        return
    layer = mesh.uv_layers.new(name=UV_NAME)
    flat = [c for face in uvs for uv in face for c in uv]
    if len(flat) != 2 * len(mesh.loops):
        raise ValueError(f"uvs: {len(flat) // 2} corners for {len(mesh.loops)} loops")
    layer.data.foreach_set("uv", flat)


# ------------------------------------------------------------------ node helpers
class Tree:
    def __init__(self, mat):
        self.nt = mat.node_tree
        self.x = -1600

    def node(self, kind, **props):
        n = self.nt.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        n.location = (self.x, 0)
        self.x += 120
        return n

    def link(self, out, inp):
        self.nt.links.new(out, inp)

    def math(self, op, a, b=None, clamp=False):
        n = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        for k, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[k].default_value = v
            else:
                self.link(v, n.inputs[k])
        return n.outputs[0]

    def smooth(self, value, lo, hi):
        n = self.node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        self.link(value, n.inputs["Value"])
        n.inputs["From Min"].default_value = lo
        n.inputs["From Max"].default_value = hi
        return n.outputs["Result"]

    def mix(self, fac, a, b, blend="MIX"):
        """Colour mix: a where fac = 0, b where fac = 1. a, b: socket or RGBA tuple; fac: socket or float."""
        n = self.node("ShaderNodeMix", data_type="RGBA", blend_type=blend, clamp_factor=True)
        ins = [s for s in n.inputs if s.type == "RGBA"]
        fac_in = next(s for s in n.inputs if s.name == "Factor" and s.type == "VALUE")
        for sock, v in ((fac_in, fac), (ins[0], a), (ins[1], b)):
            if isinstance(v, (int, float, tuple)):
                sock.default_value = v
            else:
                self.link(v, sock)
        return next(s for s in n.outputs if s.type == "RGBA")

    def vec(self, op, a, b):
        n = self.node("ShaderNodeVectorMath", operation=op)
        for k, v in enumerate((a, b)):
            if isinstance(v, tuple):
                n.inputs[k].default_value = v
            else:
                self.link(v, n.inputs[k])
        return n.outputs[0]

    def noise(self, vector, scale, detail=4.0):
        n = self.node("ShaderNodeTexNoise")
        self.link(vector, n.inputs["Vector"])
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        return n.outputs["Fac"]


def _shade(rgba, k):
    return (rgba[0] * k, rgba[1] * k, rgba[2] * k, 1.0)


def _pattern(t, p, uv, obj, base, accent):
    """(colour socket, height socket or None) for a pattern. uv is in metres."""
    pat, s = p.get("pattern", "none"), max(float(p.get("scale_m", 1.0)), 1e-3)
    style = p.get("style", "")
    if pat in ("brick", "stone", "tile", "shingle", "slate", "paving"):
        # unit width and height of one course, and mortar size, all in metres
        w, h, mortar, bias = {
            "brick": (s, s * 0.32, 0.01, 0.0),
            "stone": (s * 1.4, s * 0.7, 0.012, 0.0),            # ashlar: dressed blocks in courses
            "tile": (s * 0.8, s, 0.012, 0.0),
            "shingle": (s * 1.3, s * 0.55, 0.008, -0.2),
            "slate": (s * 1.1, s * 0.5, 0.006, 0.0),
            "paving": (s, s, 0.008, 0.0),
        }[pat]
        n = t.node("ShaderNodeTexBrick", offset=0.5)
        t.link(uv, n.inputs["Vector"])
        n.inputs["Color1"].default_value = _shade(base, 1.06)
        n.inputs["Color2"].default_value = _shade(base, 0.88)
        n.inputs["Mortar"].default_value = accent
        n.inputs["Scale"].default_value = 1.0
        n.inputs["Mortar Size"].default_value = mortar
        n.inputs["Mortar Smooth"].default_value = 0.2
        n.inputs["Bias"].default_value = bias
        n.inputs["Brick Width"].default_value = w
        n.inputs["Row Height"].default_value = h
        col = t.mix(0.5 if pat == "stone" else 1.0, n.outputs["Color"],
                    t.mix(t.noise(uv, 3.0 / s, 2.0), _shade(base, 0.8), _shade(base, 1.1)), "OVERLAY")
        return col, t.math("SUBTRACT", 1.0, n.outputs["Fac"])
    if pat in ("siding", "metal"):
        # bands: siding boards across the face (v), standing seams down a metal roof (u)
        sep = t.node("ShaderNodeSeparateXYZ")
        t.link(uv, sep.inputs[0])
        axis = sep.outputs["Y" if pat == "siding" else "X"]
        frac = t.math("FRACT", t.math("DIVIDE", axis, s))
        edge = t.smooth(frac, 0.0, 0.08 if pat == "siding" else 0.04)
        col = t.mix(edge, accent, base)
        if pat == "siding":
            col = t.mix(t.noise(uv, 4.0, 3.0), col, _shade(base, 0.92), "OVERLAY")
        return col, edge
    if pat == "bark" and style in ("", "plated"):
        v = t.node("ShaderNodeTexVoronoi", feature="DISTANCE_TO_EDGE")
        vin = t.vec("MULTIPLY", uv, (1.0, 0.5, 1.0))                # bark plates are long
        t.link(vin, v.inputs["Vector"])
        v.inputs["Scale"].default_value = 1.0 / s
        joint = t.smooth(v.outputs["Distance"], 0.0, 0.06)
        cell = t.node("ShaderNodeTexVoronoi")
        t.link(vin, cell.inputs["Vector"])
        cell.inputs["Scale"].default_value = 1.0 / s
        bw = t.node("ShaderNodeRGBToBW")                           # grey per stone or plate, not random hues
        t.link(cell.outputs["Color"], bw.inputs["Color"])
        var = t.mix(t.math("MULTIPLY", bw.outputs["Val"], 0.5), _shade(base, 0.85), _shade(base, 1.15))
        return t.mix(joint, accent, var), joint
    if pat == "bark":
        sep = t.node("ShaderNodeSeparateXYZ")
        t.link(uv, sep.inputs[0])
        if style == "ringed":                                      # rings around the stem: bands along v
            frac = t.math("FRACT", t.math("DIVIDE", sep.outputs["Y"], s))
            h = t.smooth(frac, 0.0, 0.15)
            return t.mix(h, accent, base), h
        if style == "peeling":                                     # pale bark with dark horizontal flecks
            stretched = t.vec("MULTIPLY", uv, (1.0 / s, 6.0 / s, 1.0))
            fleck = t.smooth(t.noise(stretched, 1.0, 2.0), 0.62, 0.7)
            return t.mix(fleck, base, accent), t.math("SUBTRACT", 1.0, fleck)
        # furrowed (default) and smooth: ridges running along the stem
        k = 1.0 if style == "furrowed" else 0.25
        stretched = t.vec("MULTIPLY", uv, (1.0 / s, 0.15 / s, 1.0))
        ridge = t.smooth(t.noise(stretched, 1.0, 5.0), 0.35, 0.65)
        h = t.math("MULTIPLY", ridge, k)
        return t.mix(t.math("ADD", t.math("MULTIPLY", ridge, k), 1.0 - k), accent, base), h
    if pat == "wood":
        stretched = t.vec("MULTIPLY", uv, (1.0 / s, 0.1 / s, 1.0))
        grain = t.noise(stretched, 2.0, 6.0)
        return t.mix(grain, accent, base), grain
    if pat in ("stucco", "concrete", "membrane", "asphalt", "grass", "leaf"):
        scale = {"asphalt": 1.0 / max(s, 0.02), "grass": 1.0 / s, "leaf": 1.0 / s}.get(pat, 1.0 / s)
        nz = t.noise(uv, scale, 6.0 if pat != "membrane" else 2.0)
        amount = {"stucco": 0.5, "concrete": 0.35, "membrane": 0.3, "asphalt": 0.6, "grass": 0.7, "leaf": 0.5}[pat]
        col = t.mix(t.math("MULTIPLY", nz, amount), base, accent)
        if pat == "grass":                                         # large patches of drier grass
            col = t.mix(t.math("MULTIPLY", t.noise(uv, 0.04, 2.0), 0.6), col, _shade(accent, 1.1))
        return col, nz
    return None, None                                              # none, glass, water: flat colour


def make_material(name, role, hex_color, pbr=None):
    """A material with the flat colour for Workbench and, with a pbr descriptor, a procedural node tree."""
    rgba = hex_to_rgba(hex_color)
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = rgba                      # Workbench: the flat colour, as before
    if mat.node_tree is None:                     # Blender 4.x; 5.x materials have nodes already
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is None:
        return mat
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = ROUGHNESS.get(role, 0.8)
    if not pbr:
        return mat
    t = Tree(mat)
    bsdf.inputs["Roughness"].default_value = float(pbr.get("roughness", 0.8))
    bsdf.inputs["Metallic"].default_value = float(pbr.get("metallic", 0.0))
    accent = hex_to_rgba(pbr.get("accent", hex_color))
    coords = t.node("ShaderNodeTexCoord")
    uvmap = t.node("ShaderNodeUVMap", uv_map=UV_NAME)
    uv = uvmap.outputs["UV"]

    tint = t.node("ShaderNodeAttribute", attribute_type="OBJECT", attribute_name="tint")
    wear = t.node("ShaderNodeAttribute", attribute_type="OBJECT", attribute_name="wear")
    base = t.mix(1.0, rgba, tint.outputs["Color"], "ADD")         # per-instance colour shift (0 if absent)
    col, height = _pattern(t, pbr, uv, coords, rgba, accent)
    if col is not None:
        col = t.mix(1.0, col, tint.outputs["Color"], "ADD")
        if role in ("wall",):                                       # tops of walls (flat roofs) stay plain
            geo = t.node("ShaderNodeNewGeometry")
            sep = t.node("ShaderNodeSeparateXYZ")
            t.link(geo.outputs["Normal"], sep.inputs[0])
            col = t.mix(t.smooth(sep.outputs["Z"], 0.6, 0.8), col, base)
    else:
        col = base

    w = float(pbr.get("weathering", 0.0))
    if w > 0:
        # grime: darkest at the object's base, fading out by 3 m, broken up by noise; plus vertical streaks
        sep = t.node("ShaderNodeSeparateXYZ")
        t.link(coords.outputs["Object"], sep.inputs[0])
        low = t.math("SUBTRACT", 1.0, t.smooth(sep.outputs["Z"], 0.0, 3.0))
        streaks = t.smooth(t.noise(t.vec("MULTIPLY", coords.outputs["Object"], (4.0, 4.0, 0.3)), 1.0, 3.0), 0.55, 0.8)
        dirt = t.math("MAXIMUM", low, t.math("MULTIPLY", streaks, 0.6))
        dirt = t.math("MULTIPLY", dirt, t.noise(coords.outputs["Object"], 0.8, 3.0))
        amount = t.math("ADD", wear.outputs["Fac"], w)
        fac = t.math("MULTIPLY", dirt, t.math("MULTIPLY", amount, 1.2), clamp=True)
        col = t.mix(fac, col, _shade(rgba, 0.45))
        faded = t.math("MULTIPLY", amount, 0.25, clamp=True)        # sun-faded towards grey
        col = t.mix(faded, col, (0.35, 0.35, 0.35, 1.0))
    t.link(col, bsdf.inputs["Base Color"])
    if height is not None:
        bump = t.node("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.35
        bump.inputs["Distance"].default_value = 0.02
        t.link(height, bump.inputs["Height"])
        t.link(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


class Materials:
    """One Blender material per (role, colour, pbr), shared by every object that uses it."""

    def __init__(self):
        self.cache = {}

    def get(self, role, hex_color, pbr=None):
        key = (role, hex_color.lower(), tuple(sorted((pbr or {}).items())))
        if key not in self.cache:
            name = f"{role}_{hex_color.lstrip('#')}" + (f"_{pbr['pattern']}" if pbr else "")
            self.cache[key] = make_material(name, role, hex_color, pbr)
        return self.cache[key]

    def entry(self, m):
        """A raw-mesh material entry {"role", "color", "pbr"?}."""
        return self.get(m["role"], m["color"], m.get("pbr"))
