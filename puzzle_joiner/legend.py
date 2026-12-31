"""Legends: page regions placed beside the assembled map, kept upright on export.

A legend is an ordinary `PuzzlePiece` with `is_legend` set. It carries its own
copy of the pixels it was cut from, so editing the source page cannot punch holes
in it, and the same region can be included any number of times.

On the canvas a legend rotates freely, which is what lets a user line it up
against a map that sits at an arbitrary angle. The export throws that rotation
away: it pivots the legend about its *anchor* — the point of the legend nearest
the assembled map — and emits it axis-aligned. Pivoting on the anchor is what
keeps the legend as close to the map as the user placed it, whatever rotation the
export applies to the map itself.
"""

import math

import cv2
import numpy as np

from .model import PuzzlePiece

# Points sampled along each outline edge when looking for the anchor. Sampling
# matters because the nearest point of a legend to the map is usually in the
# middle of an edge, not on one of the four corners.
_ANCHOR_SAMPLES = 64

# Clearance left between two shapes the separation pass had to pull apart.
SEPARATION_MARGIN = 1.0


def make_legend_piece(source: PuzzlePiece, legend_rect: tuple,
                      lasso_poly: list = None, instance: int = 1,
                      display_name: str = "", lasso_holes: list = None) -> PuzzlePiece:
    """Cut a legend instance out of `source`.

    `legend_rect`, `lasso_poly` and `lasso_holes` are in the source page's
    full-image pixel coords — the space the cut dialog reports. The result owns
    its pixels and is positioned over the region it came from, so it starts
    where the user drew it.
    """
    x, y, w, h = (int(v) for v in legend_rect)
    piece = PuzzlePiece()
    piece.is_legend = True
    piece.source_path = source.source_path
    piece.source_file = source.source_file
    piece.legend_source_key = source.layout_key()
    piece.legend_rect = (x, y, w, h)
    piece.legend_instance = instance
    piece.display_name = display_name or f"Legend {instance}"

    # Take the alpha the page had before any lasso masking: a lasso drawn around
    # the map must not make the legend transparent.
    img = source.image[y:y + h, x:x + w].copy()
    if source._base_alpha is not None:
        img[:, :, 3] = source._base_alpha[y:y + h, x:x + w]
    piece.image = img

    if lasso_poly or lasso_holes:
        piece.apply_crop(
            (0, 0, w, h),
            [(px - x, py - y) for px, py in lasso_poly] if lasso_poly else None,
            [[(px - x, py - y) for px, py in ring] for ring in lasso_holes]
            if lasso_holes else None)

    # Place it where it was cut from, in the source page's own frame.
    M = source.get_affine_matrix()
    ox, oy = source.crop_rect[:2] if source.crop_rect is not None else (0, 0)
    local = np.array([[[x + w / 2.0 - ox, y + h / 2.0 - oy]]], dtype=np.float32)
    world = cv2.transform(local, M.astype(np.float32)).reshape(2)
    piece.x, piece.y = float(world[0]), float(world[1])
    piece.rotation_deg = source.rotation_deg
    piece.scale = source.scale
    return piece


def clone_legend_piece(legend: PuzzlePiece, instance: int,
                       display_name: str = "") -> PuzzlePiece:
    """Duplicate a legend instance, offset enough to be visible underneath."""
    piece = PuzzlePiece()
    for attr in ("source_path", "source_file", "legend_source_key", "legend_rect",
                 "rotation_deg", "scale"):
        setattr(piece, attr, getattr(legend, attr))
    piece.is_legend = True
    piece.legend_instance = instance
    piece.display_name = display_name or f"Legend {instance}"
    # Its own buffer: `apply_crop` writes the alpha channel in place.
    piece.image = legend.image.copy()
    if legend._base_alpha is not None:
        piece.image[:, :, 3] = legend._base_alpha
    if legend.has_mask():
        piece.apply_crop(legend.crop_rect, legend.lasso_poly, legend.lasso_holes)
    else:
        piece.crop_rect = legend.crop_rect
    w, h = piece._cropped_size()
    piece.x = legend.x + w * 0.1
    piece.y = legend.y + h * 0.1
    return piece


def transformed_hull(pairs) -> np.ndarray:
    """Convex hull of (piece, affine) pairs' opaque extents, or None if empty."""
    pts = []
    for piece, M in pairs:
        outline = piece.get_outline_points().reshape(-1, 1, 2)
        pts.append(cv2.transform(outline, M.astype(np.float32)).reshape(-1, 2))
    if not pts:
        return None
    all_pts = np.vstack(pts).astype(np.float32)
    if len(all_pts) < 3:
        return all_pts
    return cv2.convexHull(all_pts).reshape(-1, 2)


def transformed_outline(piece: PuzzlePiece, M: np.ndarray) -> np.ndarray:
    """A piece's opaque outline in world coords, concavities and all."""
    pts = piece.get_outline_points().reshape(-1, 1, 2)
    return cv2.transform(pts, M.astype(np.float32)).reshape(-1, 2)


def transformed_holes(piece: PuzzlePiece, M: np.ndarray) -> list:
    """A piece's hole rings in world coords, as a list of Nx2 arrays."""
    return [cv2.transform(ring.reshape(-1, 1, 2), M.astype(np.float32)).reshape(-1, 2)
            for ring in piece.get_hole_outlines()]


def map_regions(pieces) -> list:
    """Each non-legend piece as (outline, holes) in world coords. [] without a map.

    Outlines, and not hulls. One hull over the whole map fills in every bend of
    the road it follows; a hull per page still came out two to three times the
    area the page covers. Legends pushed clear of a shape that size finished up
    to 120 m from the map they belong to, having been moved as much as 250 m to
    get there. A legend only has to clear the map, so the map is what it is
    measured against.

    A hole is ground the piece does not cover, so it is not map either, and a
    legend may sit in one. Holes stay paired with the piece they were cut from
    rather than pooled: where two pages overlap, one page's hole can be covered
    by the other's pixels, and only the pairing can tell.
    """
    out = []
    for p in pieces:
        if p.is_legend or len(p.get_outline_points()) < 3:
            continue
        M = p.get_affine_matrix()
        out.append((transformed_outline(p, M), transformed_holes(p, M)))
    return out


def map_outlines(pieces) -> list:
    """Each non-legend piece's outline in world coords. [] without a map."""
    return [outline for outline, _ in map_regions(pieces)]


def map_holes(pieces) -> list:
    """Each non-legend piece's holes in world coords, aligned with map_outlines."""
    return [holes for _, holes in map_regions(pieces)]


def convex_parts(polygon: np.ndarray, holes=()) -> list:
    """A simple polygon, less its holes, split into convex pieces.

    `_ray_overlap_interval` clips a ray against a Minkowski difference and
    needs both shapes convex. Whichever way the pieces are cut they cover the
    region exactly, so nothing is fattened to buy that convexity.

    Without holes that is ear clipping, and the pieces are triangles. With
    them it is `_slab_parts`, and they are trapezoids. The hole is left
    uncovered either way, which is what lets a legend stand in it.
    """
    pts = _ring_list(polygon)
    if len(pts) < 3:
        return []
    rings = [r for r in (_ring_list(h) for h in holes) if len(r) >= 3]
    if rings:
        return _slab_parts(pts, rings)
    if _signed_area(pts) < 0.0:
        pts.reverse()

    remaining = list(range(len(pts)))
    triangles = []
    # Each pass clips at least one ear off a simple polygon, so the count is a
    # termination guard rather than a tuning knob.
    for _ in range(len(pts)):
        if len(remaining) <= 3:
            break
        for k in range(len(remaining)):
            prev, ear, nxt = (remaining[k - 1], remaining[k],
                              remaining[(k + 1) % len(remaining)])
            a, b, c = pts[prev], pts[ear], pts[nxt]
            if _cross2(a, b, c) <= 0.0:
                continue  # reflex corner, not an ear
            if any(_in_triangle(pts[j], a, b, c)
                   for j in remaining if j not in (prev, ear, nxt)):
                continue  # another vertex is inside, so it is not an ear
            triangles.append(np.array([a, b, c], dtype=np.float32))
            remaining.pop(k)
            break
        else:
            break  # nothing clippable left; keep what the fan gave us
    if len(remaining) >= 3:
        triangles.append(np.array([pts[i] for i in remaining[:3]], dtype=np.float32))
        for k in range(3, len(remaining)):
            triangles.append(np.array(
                [pts[remaining[0]], pts[remaining[k - 1]], pts[remaining[k]]],
                dtype=np.float32))
    return triangles


def _ring_list(polygon) -> list:
    """A polygon as a list of (x, y) floats, without a repeated closing point."""
    pts = [(float(x), float(y)) for x, y in polygon]
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts.pop()
    return pts


def _slab_parts(outer: list, holes: list) -> list:
    """A holed polygon as convex trapezoids, cut along vertical slabs.

    Bridging each hole into the outline and ear clipping the result is the
    usual move, but two bridges can meet at a vertex and hand the ear clipping
    a polygon it cannot read — measured as triangles overlapping each other and
    the hole covered twice over. Slabs need no visibility reasoning at all.

    Between two neighbouring vertex x no vertex exists, so the edges crossing
    that slab are fixed and their y vary linearly: every other crossing opens a
    covered interval and the next closes it, which makes each interval exactly
    one trapezoid. Pairing the crossings by parity is also what gets a hole
    overlapping the outline's edge right — the bite is cut, and the part of the
    hole hanging outside adds nothing, since only intervals inside the outline
    are kept.
    """
    rings = [outer] + holes
    edges = [(a, b) for ring in rings
             for a, b in zip(ring, ring[1:] + ring[:1])
             if a[0] != b[0]]
    xs = sorted({p[0] for ring in rings for p in ring})
    contour = np.array(outer, dtype=np.float32).reshape(-1, 1, 2)
    parts = []
    for left, right in zip(xs, xs[1:]):
        if right - left < 1e-12:
            continue
        mid = (left + right) / 2.0
        crossings = []
        for a, b in edges:
            if (a[0] <= mid) == (b[0] <= mid):
                continue
            t = (mid - a[0]) / (b[0] - a[0])
            crossings.append((a[1] + t * (b[1] - a[1]), (a, b)))
        crossings.sort(key=lambda c: c[0])
        for i in range(0, len(crossings) - 1, 2):
            lo, hi = crossings[i], crossings[i + 1]
            centre = (mid, (lo[0] + hi[0]) / 2.0)
            if cv2.pointPolygonTest(contour, centre, False) < 0:
                continue        # a hole reaching past the outline, not covered
            quad = np.array([[left, _edge_y(lo[1], left)],
                             [right, _edge_y(lo[1], right)],
                             [right, _edge_y(hi[1], right)],
                             [left, _edge_y(hi[1], left)]], dtype=np.float32)
            parts.append(quad)
    return parts


def _edge_y(edge, x: float) -> float:
    """Where an edge sits at `x`. The edge spans the slab, so this interpolates."""
    a, b = edge
    return a[1] + (x - a[0]) * (b[1] - a[1]) / (b[0] - a[0])


def _signed_area(pts) -> float:
    return sum((pts[i][0] * pts[(i + 1) % len(pts)][1]
                - pts[(i + 1) % len(pts)][0] * pts[i][1])
               for i in range(len(pts))) / 2.0


def _cross2(a, b, c) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _in_triangle(p, a, b, c) -> bool:
    d1, d2, d3 = _cross2(a, b, p), _cross2(b, c, p), _cross2(c, a, p)
    return (d1 >= 0 and d2 >= 0 and d3 >= 0) or (d1 <= 0 and d2 <= 0 and d3 <= 0)


def _usable_hulls(hulls) -> list:
    """Drop the shapes with too few points to enclose anything."""
    return [h for h in hulls if h is not None and len(h) >= 3]


def _contours(hulls):
    return [h.reshape(-1, 1, 2).astype(np.float32) for h in hulls]


def _regions(hulls, holes=None) -> list:
    """Each usable outline paired with its holes, as contours for the depth test.

    Holes are matched to outlines by position, and an outline dropped for having
    too few points takes its holes with it, so the two cannot drift apart.
    """
    hulls = list(hulls or [])
    holes = list(holes or [])
    holes += [()] * max(0, len(hulls) - len(holes))
    return [(h.reshape(-1, 1, 2).astype(np.float32), _contours(_usable_hulls(hs)))
            for h, hs in zip(hulls, holes)
            if h is not None and len(h) >= 3]


def _boundaries(hulls, holes=None) -> list:
    """Every edge a legend can be measured against: outlines and hole rims both.

    For a distance to the map's edge a hole rim is simply more edge, so the two
    need no telling apart here — only the depth test cares which side is which.
    """
    bounds = _usable_hulls(hulls or [])
    for rings in (holes or []):
        bounds.extend(_usable_hulls(rings or []))
    return bounds


def _region_depth(point, region) -> float:
    """Signed distance into one piece, counting its holes as not being it."""
    outer, holes = region
    depth = cv2.pointPolygonTest(outer, point, True)
    for hole in holes:
        d = cv2.pointPolygonTest(hole, point, True)
        if d >= 0:
            return -d       # inside the hole, so off this piece by the rim gap
        depth = min(depth, -d)
    return depth


def _depth_in_map(point, regions) -> float:
    """Signed distance into the map: positive inside any piece, else negative.

    Taking the maximum is what makes a list of pieces behave as one map — a
    point inside any of them is inside, and outside them all the largest value
    is the one nearest a boundary. A point in a hole is inside that piece's
    outline and still outside the map, unless another piece covers the hole.
    """
    return max(_region_depth(point, r) for r in regions)


def _densify(pts: np.ndarray, per_edge: int = _ANCHOR_SAMPLES) -> np.ndarray:
    """Sample a closed polygon's edges so a nearest point can land mid-edge."""
    if len(pts) < 2:
        return pts.astype(np.float32)
    steps = np.linspace(0.0, 1.0, per_edge, endpoint=False).reshape(-1, 1)
    rolled = np.roll(pts, -1, axis=0)
    edges = [a + (b - a) * steps for a, b in zip(pts, rolled)]
    return np.vstack(edges).astype(np.float32)


def _anchor_and_score(legend: PuzzlePiece, regions):
    """(local anchor, score) for one legend; lower scores are nearer the map."""
    local = legend.get_outline_points()
    if not regions:
        return local.mean(axis=0), 0.0
    dense = _densify(local)
    M = legend.get_affine_matrix().astype(np.float32)
    world = cv2.transform(dense.reshape(-1, 1, 2), M).reshape(-1, 2)
    # Depth is positive inside the map, so negating orders the candidates as:
    # deepest inside, then nearest outside.
    dists = [-_depth_in_map((float(px), float(py)), regions)
             for px, py in world]
    best = int(np.argmin(dists))
    return dense[best], dists[best]


def anchor_local(legend: PuzzlePiece, hulls, holes=None) -> np.ndarray:
    """The legend-local point to pivot on: the one nearest the assembled map.

    Falls back to the centre of the legend's outline when there is no map.
    Distances are measured in canvas space; the export's global rotation is
    rigid, so the winning point is the same one in export space.

    For a legend standing in a hole the nearest map edge is the hole's rim, so
    the pivot lands against the rim and the uprighting swings the legend about
    a point inside the hole.
    """
    return _anchor_and_score(legend, _regions(hulls, holes))[0]


def legend_units(pieces) -> list:
    """Indices of the legends that move as one: each group, and every ungrouped legend alone."""
    units = []
    groups = {}
    for i, piece in enumerate(pieces):
        if not piece.is_legend:
            continue
        if not piece.legend_group:
            units.append([i])
        elif piece.legend_group in groups:
            groups[piece.legend_group].append(i)
        else:
            groups[piece.legend_group] = [i]
            units.append(groups[piece.legend_group])
    return units


def unit_anchors(pieces, members, hulls, holes=None) -> dict:
    """Each member's local coordinates of the unit's shared pivot.

    The pivot is the member point nearest the map. Uprighting every member
    about the same point turns the unit as one rigid body, so a group keeps
    its arrangement.
    """
    regions = _regions(hulls, holes)
    scored = [(_anchor_and_score(pieces[i], regions), i) for i in members]
    (local, _), owner = min(scored, key=lambda item: (item[0][1], item[1]))
    M = pieces[owner].get_affine_matrix()
    pivot = M @ np.array([local[0], local[1], 1.0])
    anchors = {owner: local}
    for i in members:
        if i != owner:
            inv = cv2.invertAffineTransform(pieces[i].get_affine_matrix())
            anchors[i] = inv @ np.array([pivot[0], pivot[1], 1.0])
    return anchors


def _nearest_on_segment(p, a, b):
    """Closest point to p on segment ab."""
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-12:
        return a
    t = min(max(float((p - a) @ ab) / denom, 0.0), 1.0)
    return a + ab * t


def nearest_hull_point(point: np.ndarray, hull: np.ndarray) -> np.ndarray:
    """Closest point to `point` on a hull polygon's boundary."""
    best = None
    best_d = float("inf")
    rolled = np.roll(hull, -1, axis=0)
    for a, b in zip(hull, rolled):
        c = _nearest_on_segment(point, a, b)
        d = float(np.sum((c - point) ** 2))
        if d < best_d:
            best_d = d
            best = c
    return best


def nearest_map_point(point: np.ndarray, hulls) -> np.ndarray:
    """Closest point to `point` on the boundary of any of the map's pieces."""
    best = None
    best_d = float("inf")
    for hull in hulls:
        candidate = nearest_hull_point(point, hull)
        d = float(np.sum((candidate - point) ** 2))
        if d < best_d:
            best_d = d
            best = candidate
    return best


def anchor_pair(legend: PuzzlePiece, pieces) -> tuple:
    """World-space (legend anchor, nearest map point) for a legend, or None.

    Used by the canvas to show which point the export will pivot on. For a
    grouped legend that is the group's shared pivot.
    """
    regions = map_regions(pieces)
    if not regions:
        return None
    hulls = [outline for outline, _ in regions]
    holes = [rings for _, rings in regions]
    pieces = list(pieces)
    if legend not in pieces:
        pieces.append(legend)
    unit = next(u for u in legend_units(pieces) if pieces.index(legend) in u)
    local = unit_anchors(pieces, unit, hulls, holes)[pieces.index(legend)]
    M = legend.get_affine_matrix().astype(np.float32)
    world = cv2.transform(np.asarray(local, np.float32).reshape(1, 1, 2), M).reshape(2)
    return world, nearest_map_point(world, _boundaries(hulls, holes))


def _outward_direction(anchor_world, hulls, legend_pts, holes=None) -> tuple:
    """(unit vector away from the map, whether the legend starts on top of it).

    Normally that is the direction from the map's nearest point out to the
    anchor. When the anchor is *inside* the map the legend already overlaps it,
    and the shortest way clear is towards the nearest edge — the opposite sign.
    """
    regions = _regions(hulls, holes)
    bounds = _boundaries(hulls, holes)
    if regions:
        point = (float(anchor_world[0]), float(anchor_world[1]))
        inside = _depth_in_map(point, regions) >= 0
        near = nearest_map_point(anchor_world.astype(np.float32), bounds)
        away = (near - anchor_world) if inside else (anchor_world - near)
        length = float(np.linalg.norm(away))
        if length > 1e-6:
            return away / length, inside
        away = legend_pts.mean(axis=0) - np.vstack(bounds).mean(axis=0)
        length = float(np.linalg.norm(away))
        if length > 1e-6:
            return away / length, inside
        return np.array([1.0, 0.0]), inside
    return np.array([1.0, 0.0]), False


def _ray_overlap_interval(moving, static, direction):
    """Range of t for which `moving + t*direction` meets `static`, or None.

    `moving + t*d` meets `static` exactly when `t*d` lies in the Minkowski
    difference `static (-) moving`. That set is convex, so the overlapping t form
    a single interval, which falls out of clipping the ray against its edges.
    """
    diff = (static[:, None, :] - moving[None, :, :]).reshape(-1, 2)
    if len(diff) < 3:
        return None
    poly = cv2.convexHull(diff.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    if len(poly) < 3:
        return None
    centre = poly.mean(axis=0)
    t_lo, t_hi = -math.inf, math.inf
    for p, q in zip(poly, np.roll(poly, -1, axis=0)):
        edge = q - p
        normal = np.array([edge[1], -edge[0]])
        if normal @ (centre - p) > 0:
            normal = -normal              # point it out of the polygon
        # Inside this edge means normal . x <= offset, with x = t * direction.
        offset = float(normal @ p)
        denom = float(normal @ direction)
        if abs(denom) < 1e-12:
            if offset < 0:
                return None               # ray runs parallel and outside
            continue
        t = offset / denom
        if denom > 0:
            t_hi = min(t_hi, t)
        else:
            t_lo = max(t_lo, t)
    if t_lo > t_hi:
        return None
    return t_lo, t_hi


def _perp_extent(points, perp) -> tuple:
    """A shape's extent across the ray, as (min, max) of its projection."""
    proj = points @ perp
    return float(proj.min()), float(proj.max())


def _clear_distance(moving_parts, obstacles, direction) -> float:
    """Smallest t >= 0 putting every part of the mover clear of every obstacle.

    `moving_parts` is a list because the mover must be convex for the ray
    clipping, and a lassoed legend need not be. One convex piece at a time keeps
    the maths exact, where a hull over the lot would have the legend shoved out
    of ground its own outline never reached — which matters for a legend that
    only just fits where it stands.
    """
    # Sideways extents first. Translating along the ray does not change what a
    # shape covers across it, so two shapes whose sideways extents miss can
    # never meet, whatever t — and the exact clipping need not be run at all.
    # That is most of the pairs: a legend is narrow and the map it sits under
    # is long.
    perp = np.array([-direction[1], direction[0]])
    bands = [(m, _perp_extent(m, perp)) for m in moving_parts]
    spans = []
    for obstacle in obstacles:
        o_lo, o_hi = _perp_extent(obstacle, perp)
        for moving, (lo, hi) in bands:
            if o_hi < lo - 1e-9 or o_lo > hi + 1e-9:
                continue
            span = _ray_overlap_interval(moving, obstacle, direction)
            if span is not None and span[1] >= 0:
                spans.append(span)
    t = 0.0
    moved = True
    while moved:
        moved = False
        for lo, hi in spans:
            if lo <= t <= hi:
                # Clearing one obstacle can slide into another, so re-check all.
                t = hi + SEPARATION_MARGIN
                moved = True
    return t


def _separation_shift(moving, obstacles, outward, allow_reverse=False) -> np.ndarray:
    """Shortest translation clearing every obstacle, over a few directions.

    Straight outward is tried first, then sideways. Two legends side by side
    overlap across their outward axis, where shoving one of them past the other's
    whole depth is a far bigger move than nudging it a little to the side.

    Going back towards the map is only on the table once the legend is already
    sitting on it: for a legend that starts clear, crossing to the far side would
    be a wild move even where it measures shorter.
    """
    perp = np.array([-outward[1], outward[0]])
    candidates = [outward, perp, -perp]
    if allow_reverse:
        candidates.append(-outward)
    best_t, best_dir = math.inf, outward
    for direction in candidates:
        t = _clear_distance(moving, obstacles, direction)
        if t < best_t - 1e-9:
            best_t, best_dir = t, direction
    return best_t * best_dir


def separate_legends(pieces, affines, anchors) -> list:
    """Nudge uprighted legends until none overlaps the map or another legend.

    Uprighting pivots each unit on its own anchor, which changes its footprint
    and can drive it into a neighbour that was clear on the canvas — the pivots
    are per unit, so nothing about the rotation keeps two of them apart.

    A group is one unit (see `legend_units`): it is measured and moved as a
    whole, so its members keep their arrangement. Units are resolved
    nearest-the-map first, so the closest one keeps its place and the farther
    one yields; ties go to the lower instance number, which makes the result
    independent of the order pieces arrive in.
    """
    units = legend_units(pieces)
    if not units:
        return affines
    result = list(affines)
    regions = [(transformed_outline(p, M), transformed_holes(p, M))
               for p, M in zip(pieces, affines) if not p.is_legend]
    regions = [(o, h) for o, h in regions if o is not None and len(o) >= 3]
    hulls = [o for o, _ in regions]
    holes = [h for _, h in regions]
    # Outlines and hole rims answer "how far from the map"; the triangles of an
    # outline less its holes are what the ray clipping can work against, and
    # they leave a hole open for a legend to stand in.
    bounds = _boundaries(hulls, holes)
    points = {i: transformed_outline(pieces[i], affines[i]).astype(np.float64)
              for unit in units for i in unit}
    parts = {i: _convex_cover(points[i]) for unit in units for i in unit}

    def rank(unit):
        instance = min(pieces[i].legend_instance for i in unit)
        if not bounds:
            return (0.0, instance)
        gap = min(float(np.linalg.norm(p - nearest_map_point(p, bounds)))
                  for i in unit for p in points[i].astype(np.float32))
        return (gap, instance)

    obstacles = [t.astype(np.float64)
                 for o, hs in regions for t in convex_parts(o, hs)]
    for unit in sorted(units, key=rank):
        moving = [part for i in unit for part in parts[i]]
        first = unit[0]
        anchor_world = result[first] @ np.array([anchors[first][0], anchors[first][1], 1.0])
        outward, on_the_map = _outward_direction(
            anchor_world, hulls, np.vstack([points[i] for i in unit]), holes)
        shift = _separation_shift(moving, obstacles, outward,
                                  allow_reverse=on_the_map)
        if np.any(shift):
            for i in unit:
                M = result[i].copy()
                M[:, 2] += shift
                result[i] = M
            moving = [part + shift for part in moving]
        obstacles.extend(moving)
    return result


def _convex_cover(outline) -> list:
    """An outline as convex pieces: itself when it is convex, else its triangles.

    A legend is usually a rectangle, and a rectangle is its own hull, so the
    common case costs one shape as before. Only a lassoed legend pays for the
    triangles, and only there do they buy anything.
    """
    pts = np.asarray(outline, dtype=np.float64)
    if len(pts) < 3:
        return []
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
    if len(hull) < 3:
        return []
    if abs(_signed_area(pts)) >= 0.999 * abs(_signed_area(hull)):
        return [hull.astype(np.float64)]
    return [t.astype(np.float64) for t in convex_parts(pts)]


def upright_affine(M: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """Strip rotation from affine M, keeping local point `anchor` where M puts it.

    Scale is read back off M rather than taken from the piece, so a scale folded
    in by the caller survives.
    """
    ax, ay = float(anchor[0]), float(anchor[1])
    wx = M[0, 0] * ax + M[0, 1] * ay + M[0, 2]
    wy = M[1, 0] * ax + M[1, 1] * ay + M[1, 2]
    s = math.hypot(M[0, 0], M[1, 0])
    return np.array([[s, 0.0, wx - s * ax],
                     [0.0, s, wy - s * ay]], dtype=np.float64)
