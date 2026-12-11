"""Surface materials: what a finish (brick walls, a tile roof, ...) means in numbers.

A raw mesh's material list is one entry per role (pba.geometry.MATERIALS). Every entry has a flat
"color", which is all that Workbench, the measurements and the previews use. With a finish, entries
also get a "pbr" descriptor that Eevee and Cycles turn into a procedural material (see
blender/pbr_materials.py):

    {"pattern": "brick", "scale_m": 0.215, "roughness": 0.85, "metallic": 0.0,
     "accent": "#c9c2b6", "weathering": 0.3}

pattern     none | brick | stone | stucco | siding | concrete | glass | tile | shingle | slate | metal |
            membrane | wood (and, from other generators, bark | leaf | asphalt | paving | grass | water)
scale_m     size of one unit of the pattern in metres: a brick's length, a tile course, a board
accent      second colour of the pattern: mortar, grout, gaps between boards or shingles
weathering  0 (new) .. 1 (old): grime towards the base, streaks, faded colour

The LLM chooses a finish by name (BuildingSpec.finish); the numbers come from the tables here.
Standard library only, so Blender's Python can import it.
"""

PATTERNS = ("none", "brick", "stone", "stucco", "siding", "concrete", "glass", "tile", "shingle", "slate",
            "metal", "membrane", "wood", "bark", "leaf", "asphalt", "paving", "grass", "water")

WALL_FINISHES = ("plain", "brick", "stone", "stucco", "siding", "concrete", "glass")
ROOF_FINISHES = ("plain", "tile", "shingle", "slate", "metal", "membrane")
WEATHERING = {"new": 0.05, "lived_in": 0.3, "old": 0.65}

# finish -> (pattern, scale_m, roughness, metallic, accent): accent is ("mix", colour, t) = mix the
# surface colour towards colour by t, or ("shade", k) = the surface colour times k
WALL = {
    "plain": ("none", 1.0, 0.8, 0.0, ("shade", 1.0)),
    "brick": ("brick", 0.215, 0.85, 0.0, ("mix", "#d8d2c4", 0.75)),
    "stone": ("stone", 0.45, 0.9, 0.0, ("shade", 0.7)),
    "stucco": ("stucco", 0.3, 0.92, 0.0, ("shade", 0.88)),
    "siding": ("siding", 0.2, 0.7, 0.0, ("shade", 0.65)),
    "concrete": ("concrete", 0.6, 0.85, 0.0, ("shade", 0.85)),
    "glass": ("glass", 1.5, 0.08, 0.6, ("mix", "#30363c", 0.8)),
}
ROOF = {
    "plain": ("none", 1.0, 0.8, 0.0, ("shade", 1.0)),
    "tile": ("tile", 0.3, 0.75, 0.0, ("shade", 0.6)),
    "shingle": ("shingle", 0.25, 0.9, 0.0, ("shade", 0.55)),
    "slate": ("slate", 0.3, 0.6, 0.0, ("shade", 0.7)),
    "metal": ("metal", 0.5, 0.35, 0.8, ("shade", 0.8)),
    "membrane": ("membrane", 1.0, 0.9, 0.0, ("shade", 0.9)),
}
# roles the finish does not name keep one fixed look
FIXED = {
    "window": ("glass", 1.0, 0.05, 0.2, ("shade", 1.0)),
    "door": ("wood", 0.15, 0.6, 0.0, ("shade", 0.75)),
    "trim": ("none", 1.0, 0.7, 0.0, ("shade", 1.0)),
    "railing": ("metal", 1.0, 0.4, 0.9, ("shade", 1.0)),
}


def _rgb(hex_color):
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _hex(rgb):
    return "#" + "".join(f"{max(0, min(255, round(c))):02x}" for c in rgb)


def accent_color(color, rule):
    """The pattern's second colour from the surface colour: ("shade", k) or ("mix", other, t)."""
    if rule[0] == "shade":
        return _hex(c * rule[1] for c in _rgb(color))
    other, t = _rgb(rule[1]), rule[2]
    return _hex(a + (b - a) * t for a, b in zip(_rgb(color), other))


def pbr(color, entry, weathering):
    pattern, scale, rough, metal, accent = entry
    return {"pattern": pattern, "scale_m": scale, "roughness": rough, "metallic": metal,
            "accent": accent_color(color, accent), "weathering": weathering}


def material_list(colors, roles, finish=None):
    """[{role, color}] in role order, plus a "pbr" descriptor on each when a finish is given.
    colors: role -> "#rrggbb"; finish: {"wall", "roof", "weathering"} or None (flat colours only)."""
    out = []
    for role in roles:
        m = {"role": role, "color": colors[role]}
        if finish:
            w = WEATHERING[finish.get("weathering", "lived_in")]
            if role == "wall":
                entry = WALL[finish.get("wall", "plain")]
            elif role == "roof":
                entry = ROOF[finish.get("roof", "plain")]
            else:
                entry = FIXED[role]
            m["pbr"] = pbr(colors[role], entry, 0.0 if role in ("window", "railing") else w)
        out.append(m)
    return out
