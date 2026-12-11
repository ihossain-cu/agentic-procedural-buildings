"""Buildings for other projects: one plain RAW MESH per building.

    from pba.export import raw_mesh
    mesh = raw_mesh(spec)            # BuildingSpec or a build payload

A raw mesh has verts [[x, y, z]], faces [[i, ...]], face_materials [k], materials [{role, color}], bbox,
radius and source, in metres, with the building's base at the origin, +z up and the front facing -y.
Optional keys (absent unless asked for, so a building without a finish exports as before):

    uvs                 one [u, v] per face corner, parallel to faces, in metres (pba.geometry.face_uvs)
    materials[].pbr     a material descriptor (pba.materials) when the spec has a finish
"""

from __future__ import annotations

from .geometry import MATERIALS, build_building, face_uvs
from .materials import material_list

RAILING = "#2b2b2b"


def raw_mesh(spec, uvs: bool | None = None) -> dict:
    """uvs: write texture coordinates; by default only when the building has a finish."""
    payload = spec.build_payload() if hasattr(spec, "build_payload") else spec
    g, stats = build_building(payload)
    colors = {**payload["palette"], "railing": RAILING}
    finish = payload.get("finish")
    x0, x1, y0, y1, z0, z1 = g.bbox()
    out = {
        "verts": [[round(c, 4) for c in v] for v in g.verts],
        "faces": [list(f) for f in g.faces],
        "face_materials": list(g.face_materials),
        "materials": material_list(colors, MATERIALS, finish),
        "bbox": [x0, x1, y0, y1, z0, z1],
        "radius": max(abs(x0), abs(x1), abs(y0), abs(y1)),
        "source": {"generator": "pba", "kind": "building", "stats": stats},
    }
    if uvs if uvs is not None else finish is not None:
        out["uvs"] = face_uvs(g)
    return out
