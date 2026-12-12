"""Footprint outlines for shaped masses (no Blender, no dependencies outside the standard library).

A mass is still sized by its bounding box (x, y, width, depth). Its optional shape says what outline
fills that box:

    rect        the box itself (the default, built by geometry.build_mass exactly as before)
    chamfered   corners cut at 45 degrees; corner = cut size as a fraction of the shorter side
    rounded     corners rounded; corner = radius as a fraction of the shorter side
    polygon     a regular polygon with `sides` sides, stretched to fill the box, flat side to the front
    circle      a circle (or ellipse) filling the box, as CIRCLE_SEGMENTS flat facets
    courtyard   the box with a rectangular court in the middle, ringed by wings of equal width

Every outline is a counter-clockwise list of (x, y) points seen from above, so the outward normal of
the edge p -> q is to its right. All outlines here are convex; a courtyard is a convex outer
rectangle plus a convex court (a hole). Segment counts are fixed, so the same shape always gives the
same points.
"""

import math

CIRCLE_SEGMENTS = 24
ROUND_SEGMENTS = 4          # facets per rounded corner
SHAPE_KINDS = ("rect", "chamfered", "rounded", "polygon", "circle", "courtyard")
EPS = 1e-6


def _corner_flags(corners):
    """Which of the four corners (front-left, front-right, back-right, back-left) are cut or rounded."""
    return {"all": (True, True, True, True), "front": (True, True, False, False),
            "back": (False, False, True, True)}[corners]


def corner_size(shape, w, d):
    return shape.get("corner", 0.2) * min(w, d)


def wing_width(shape, w, d):
    """Courtyard: width of the ring of wings around the court."""
    return (1.0 - shape.get("court", 0.5)) * min(w, d) / 2


def outline(shape, cx, cy, w, d):
    """The outer outline of a mass, counter-clockwise, starting at the left end of the front edge."""
    kind = (shape or {}).get("kind", "rect")
    x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - d / 2, cy + d / 2
    if kind in ("rect", "courtyard"):
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    if kind in ("chamfered", "rounded"):
        c = corner_size(shape, w, d)
        flags = _corner_flags(shape.get("corners", "all"))
        # corner point, and the unit directions towards the previous and the next corner
        box = [((x0, y0), (0, 1), (1, 0)), ((x1, y0), (-1, 0), (0, 1)),
               ((x1, y1), (0, -1), (-1, 0)), ((x0, y1), (1, 0), (0, -1))]
        pts = []
        for (px, py), (ax, ay), (bx, by), cut in zip(*zip(*box), flags):
            if not cut:
                pts.append((px, py))
                continue
            a = (px + ax * c, py + ay * c)         # where the corner leaves the previous edge
            bpt = (px + bx * c, py + by * c)       # where it joins the next edge
            if kind == "chamfered":
                pts += [a, bpt]
            else:                                  # quarter circle of radius c around the inset centre
                ox, oy = px + (ax + bx) * c, py + (ay + by) * c
                a0 = math.atan2(a[1] - oy, a[0] - ox)
                for k in range(ROUND_SEGMENTS + 1):
                    t = a0 + (math.pi / 2) * k / ROUND_SEGMENTS
                    pts.append((ox + c * math.cos(t), oy + c * math.sin(t)))
        return _clean(pts)
    if kind in ("polygon", "circle"):
        n = CIRCLE_SEGMENTS if kind == "circle" else shape.get("sides", 8)
        # vertices of a regular n-gon whose bottom edge is flat (its outward normal is exactly -y)
        unit = [(math.cos(-math.pi / 2 + (k - 0.5) * 2 * math.pi / n), math.sin(-math.pi / 2 + (k - 0.5) * 2 * math.pi / n))
                for k in range(n)]
        ux0, ux1 = min(p[0] for p in unit), max(p[0] for p in unit)
        uy0, uy1 = min(p[1] for p in unit), max(p[1] for p in unit)
        pts = [(x0 + (ux - ux0) / (ux1 - ux0) * w, y0 + (uy - uy0) / (uy1 - uy0) * d) for ux, uy in unit]
        pts = [(x0 if abs(x - x0) < EPS else x1 if abs(x - x1) < EPS else x,
                y0 if abs(y - y0) < EPS else y1 if abs(y - y1) < EPS else y) for x, y in pts]
        return pts
    raise ValueError(f"unknown shape kind {kind!r}")


def court_outline(shape, cx, cy, w, d):
    """The court of a courtyard mass (counter-clockwise, starting front-left), or None for other shapes."""
    if (shape or {}).get("kind") != "courtyard":
        return None
    t = wing_width(shape, w, d)
    return [(cx - w / 2 + t, cy - d / 2 + t), (cx + w / 2 - t, cy - d / 2 + t),
            (cx + w / 2 - t, cy + d / 2 - t), (cx - w / 2 + t, cy + d / 2 - t)]


def _clean(pts):
    """Drop repeated points (a corner cut that meets the next one exactly)."""
    out = []
    for p in pts:
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > EPS:
            out.append(p)
    if len(out) > 1 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= EPS:
        out.pop()
    return out


# ------------------------------------------------------------------- queries
def area(poly):
    """Signed area: positive for counter-clockwise outlines."""
    return 0.5 * sum(poly[k][0] * poly[(k + 1) % len(poly)][1] - poly[(k + 1) % len(poly)][0] * poly[k][1]
                     for k in range(len(poly)))


def edges(poly):
    """[(p, q, length, (nx, ny))] for each edge, with the outward normal of a counter-clockwise outline."""
    out = []
    for k in range(len(poly)):
        p, q = poly[k], poly[(k + 1) % len(poly)]
        dx, dy = q[0] - p[0], q[1] - p[1]
        ln = math.hypot(dx, dy)
        out.append((p, q, ln, (dy / ln, -dx / ln)))
    return out


def front_edge(poly):
    """Index of the straight front edge (outward normal -y, lying on the front of the box), or None."""
    y0 = min(p[1] for p in poly)
    best = None
    for k, (p, q, ln, (nx, ny)) in enumerate(edges(poly)):
        if ny < -1 + 1e-9 and abs(p[1] - y0) < 1e-6 and (best is None or ln > best[1]):
            best = (k, ln)
    return None if best is None else best[0]


def is_convex(poly):
    n = len(poly)
    for k in range(n):
        (ax, ay), (bx, by), (cx, cy) = poly[k], poly[(k + 1) % n], poly[(k + 2) % n]
        if (bx - ax) * (cy - by) - (by - ay) * (cx - bx) < -1e-9:
            return False
    return True


def inside_convex(poly, pt, tol=0.05):
    """True if pt lies inside (or within tol of) a convex counter-clockwise outline."""
    for p, q, ln, (nx, ny) in edges(poly):
        if (pt[0] - p[0]) * nx + (pt[1] - p[1]) * ny > tol:
            return False
    return True


def offset(poly, dist):
    """A convex outline moved outwards by dist (inwards when negative), vertex for vertex: each edge
    slides along its normal and neighbouring edges are joined where they meet. Keeps the point count,
    so the result pairs up with poly (rings, bands, parapets)."""
    es = edges(poly)
    n = len(poly)
    out = []
    for k in range(n):
        (p0, _, _, (n0x, n0y)), (p1, _, _, (n1x, n1y)) = es[k - 1], es[k]
        # point on both shifted lines: n0 . x = n0 . p0 + dist and n1 . x = n1 . p1 + dist
        c0 = n0x * p0[0] + n0y * p0[1] + dist
        c1 = n1x * p1[0] + n1y * p1[1] + dist
        det = n0x * n1y - n0y * n1x
        if abs(det) < 1e-9:                      # straight through: just shift the vertex
            out.append((poly[k][0] + n1x * dist, poly[k][1] + n1y * dist))
        else:
            out.append(((c0 * n1y - c1 * n0y) / det, (n0x * c1 - n1x * c0) / det))
    return out
