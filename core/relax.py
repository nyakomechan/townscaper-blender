"""Turn the grown topology into a usable embedding.

Two stages, in this order for a reason:

1. **Tutte.**  Pin the boundary to a convex polygon and iterate every interior
   vertex to the mean of its neighbours.  That fixed point *is* Tutte's
   barycentric embedding, so for a 3-connected planar graph the result is
   guaranteed crossing-free with convex faces.  It costs one Gauss-Seidel loop
   and buys a provably fold-free starting point.

2. **Best-fit square.**  Pull each quad toward the nearest square.  This is
   what produces the Townscaper look, and it is *not* a convex combination, so
   it can fold quads that Tutte had laid out cleanly.  Hence the flip guard: a
   step that inverts any face is rejected and retried at half size.

The square fit is closed-form.  With the corners as complex numbers
``z0..z3`` in counter-clockwise order::

    c = (z0 + z1 + z2 + z3) / 4
    w = sum_k z_k * (-i)^k / 4
    target_k = c + w * i^k

That is the exact least-squares square over all translations, rotations and
uniform scales.  Winding is load-bearing: the mirrored fit (``sum z_k * i^k``)
is a genuinely different optimum, so a backwards-wound quad relaxes toward the
wrong shape rather than merely converging slowly.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from .halfedge import HalfEdgeMesh

SQRT2 = math.sqrt(2.0)


def best_fit_square(
    corners: Sequence[Tuple[float, float]],
    size: Optional[float] = None,
) -> List[Tuple[float, float]]:
    """The square closest to ``corners`` in the least-squares sense.

    ``corners`` must be the four quad corners in counter-clockwise order.  With
    ``size`` given, the fit is forced to that edge length instead of taking the
    quad's own scale -- which is how the relaxation equalises cell sizes rather
    than preserving whatever Tutte handed it.

    Exact over all translations, rotations and uniform scales; there is no
    iteration here.
    """
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = corners
    cx = (x0 + x1 + x2 + x3) * 0.25
    cy = (y0 + y1 + y2 + y3) * 0.25
    # w = sum_k z_k * (-i)^k / 4, expanded into real arithmetic.
    wx = (x0 + y1 - x2 - y3) * 0.25
    wy = (y0 - x1 - y2 + x3) * 0.25
    if size is not None:
        mag = math.hypot(wx, wy)
        if mag > 1e-12:
            scale = (size / SQRT2) / mag
            wx *= scale
            wy *= scale
    # target_k = c + w * i^k
    return [
        (cx + wx, cy + wy),
        (cx - wy, cy + wx),
        (cx - wx, cy - wy),
        (cx + wy, cy - wx),
    ]


def _adjacency(mesh: HalfEdgeMesh) -> List[List[int]]:
    return [
        [mesh.head(h) for h in mesh.circulate_vertex(v)] for v in range(mesh.num_vertices)
    ]


def _face_table(mesh: HalfEdgeMesh) -> List[List[int]]:
    return [mesh.face_vertices(f) for f in range(mesh.num_faces)]


def _signed_areas_ok(faces: Sequence[Sequence[int]], vx: Sequence[float], vy: Sequence[float]) -> bool:
    for vs in faces:
        total = 0.0
        n = len(vs)
        for i in range(n):
            a = vs[i]
            b = vs[(i + 1) % n]
            total += vx[a] * vy[b] - vx[b] * vy[a]
        if total <= 0.0:
            return False
    return True


def pin_boundary_to_circle(mesh: HalfEdgeMesh, radius: Optional[float] = None) -> List[int]:
    """Place the boundary loop on a circle.  Returns the pinned vertices.

    Tutte needs a *convex* outer face; a circle is the least opinionated choice
    and keeps every boundary vertex equally spaced, which suits a grid grown in
    concentric rings.
    """
    loops = mesh.boundary_loops()
    if not loops:
        return []
    # boundary_loops() walks the boundary half-edges, which run clockwise since
    # the interior lies to the left of the *interior* half-edges.  Reversing
    # gives counter-clockwise, matching the winding of the faces -- pinning the
    # clockwise order onto counter-clockwise angles would mirror the whole
    # embedding and invert every single quad.
    loop = list(reversed(max(loops, key=len)))
    n = len(loop)
    if radius is None:
        radius = n * mesh.mean_edge_length() / (2.0 * math.pi) or 1.0
    for i, v in enumerate(loop):
        angle = 2.0 * math.pi * i / n
        mesh.set_position(v, radius * math.cos(angle), radius * math.sin(angle))
    return loop


def tutte(
    mesh: HalfEdgeMesh,
    iters: int = 300,
    radius: Optional[float] = None,
    tol: float = 1e-7,
) -> int:
    """Gauss-Seidel barycentric relaxation with the boundary pinned.

    Gauss-Seidel rather than Jacobi: it converges far faster and needs no
    second position buffer.  Returns the number of iterations actually run.
    """
    pinned = set(pin_boundary_to_circle(mesh, radius))
    adj = _adjacency(mesh)
    interior = [v for v in range(mesh.num_vertices) if v not in pinned]
    vx, vy = mesh.vx, mesh.vy

    # Seed the interior at the centroid so the first sweeps have somewhere sane
    # to start; leftover growth-time positions can sit far outside the circle.
    if interior:
        cx = sum(vx[v] for v in pinned) / len(pinned) if pinned else 0.0
        cy = sum(vy[v] for v in pinned) / len(pinned) if pinned else 0.0
        for v in interior:
            vx[v] = cx
            vy[v] = cy

    for step in range(1, iters + 1):
        shift = 0.0
        for v in interior:
            neighbours = adj[v]
            sx = sy = 0.0
            for u in neighbours:
                sx += vx[u]
                sy += vy[u]
            inv = 1.0 / len(neighbours)
            nx = sx * inv
            ny = sy * inv
            shift = max(shift, abs(nx - vx[v]) + abs(ny - vy[v]))
            vx[v] = nx
            vy[v] = ny
        if shift < tol:
            return step
    return iters


def square_relax(
    mesh: HalfEdgeMesh,
    iters: int = 120,
    step: float = 0.6,
    size_pull: float = 0.5,
    area_pull: float = 0.0,
    boundary_weight: float = 0.5,
    target_edge: Optional[float] = None,
) -> int:
    """Pull every quad toward a square, with a flip guard.

    ``size_pull`` blends each quad's own size toward ``target_edge``.  Without
    it a Tutte layout keeps its radially compressed interior, because a small
    quad's best-fit square is simply a small square.

    ``area_pull`` adds a separate force driving every face toward the mean
    area.  It is needed because the square fit alone does not give even cells:
    started from a perfectly uniform layout, pure shape matching *re-creates* a
    radial gradient of roughly 0.43x area at the centre against 1.26x at the
    rim, and settles there however long it runs.  Squaring cells and evening
    their areas are genuinely competing objectives on an irregular grid, so
    this is a dial, not a free win -- see :func:`area_stats` for measuring it.

    The area term is a gradient force rather than another averaged target, and
    that distinction is what makes it work.  Averaged targets dilute: a vertex
    takes the *mean* of what its faces ask for, so a long-wavelength error
    where every face pulls the same way largely cancels.  Forces add.

    ``boundary_weight`` scales how far boundary vertices move.  Leaving them
    free gives an organic outline instead of the circle Tutte pinned them to;
    setting it to 0 keeps the circle.

    Returns the number of accepted iterations.
    """
    faces = _face_table(mesh)
    if not faces:
        return 0
    if target_edge is None:
        target_edge = mesh.mean_edge_length()

    nv = mesh.num_vertices
    on_boundary = set(mesh.boundary_vertices())
    weights = [boundary_weight if v in on_boundary else 1.0 for v in range(nv)]

    vx, vy = mesh.vx, mesh.vy
    accepted = 0

    for _ in range(iters):
        acc_x = [0.0] * nv
        acc_y = [0.0] * nv
        count = [0] * nv

        mean_area = 0.0
        if area_pull > 0.0:
            total = 0.0
            for a, b, c, d in faces:
                total += (
                    vx[a] * vy[b] - vx[b] * vy[a]
                    + vx[b] * vy[c] - vx[c] * vy[b]
                    + vx[c] * vy[d] - vx[d] * vy[c]
                    + vx[d] * vy[a] - vx[a] * vy[d]
                )
            mean_area = 0.5 * total / len(faces)

        for vs in faces:
            a, b, c, d = vs
            x0, y0 = vx[a], vy[a]
            x1, y1 = vx[b], vy[b]
            x2, y2 = vx[c], vy[c]
            x3, y3 = vx[d], vy[d]

            cx = (x0 + x1 + x2 + x3) * 0.25
            cy = (y0 + y1 + y2 + y3) * 0.25
            # Inlined best_fit_square(); see it for the derivation.  Kept inline
            # because this runs once per face per iteration.
            wx = (x0 + y1 - x2 - y3) * 0.25
            wy = (y0 - x1 - y2 + x3) * 0.25

            if size_pull > 0.0:
                mag = math.hypot(wx, wy)
                if mag > 1e-12:
                    scale = (mag + (target_edge / SQRT2 - mag) * size_pull) / mag
                    wx *= scale
                    wy *= scale

            acc_x[a] += cx + wx
            acc_y[a] += cy + wy
            acc_x[b] += cx - wy
            acc_y[b] += cy + wx
            acc_x[c] += cx - wx
            acc_y[c] += cy - wy
            acc_x[d] += cx + wy
            acc_y[d] += cy - wx
            count[a] += 1
            count[b] += 1
            count[c] += 1
            count[d] += 1

            if area_pull > 0.0 and mean_area > 1e-12:
                area = 0.5 * (
                    x0 * y1 - x1 * y0
                    + x1 * y2 - x2 * y1
                    + x2 * y3 - x3 * y2
                    + x3 * y0 - x0 * y3
                )
                err = area_pull * (area - mean_area) / mean_area
                # d(area)/d(corner) is half the vector between its neighbours,
                # turned a quarter; opposite corners get the negation, so only
                # two need computing.
                gx = 0.5 * (y1 - y3)
                gy = 0.5 * (x3 - x1)
                hx = 0.5 * (y2 - y0)
                hy = 0.5 * (x0 - x2)
                acc_x[a] -= err * gx
                acc_y[a] -= err * gy
                acc_x[c] += err * gx
                acc_y[c] += err * gy
                acc_x[b] -= err * hx
                acc_y[b] -= err * hy
                acc_x[d] += err * hx
                acc_y[d] += err * hy

        # Try the full step, halving on inversion rather than plunging ahead.
        trial = step
        for _attempt in range(4):
            nx = list(vx)
            ny = list(vy)
            for v in range(nv):
                if not count[v]:
                    continue
                k = trial * weights[v]
                if k <= 0.0:
                    continue
                inv = 1.0 / count[v]
                nx[v] = vx[v] + (acc_x[v] * inv - vx[v]) * k
                ny[v] = vy[v] + (acc_y[v] * inv - vy[v]) * k
            if _signed_areas_ok(faces, nx, ny):
                mesh.vx[:] = nx
                mesh.vy[:] = ny
                vx, vy = mesh.vx, mesh.vy
                accepted += 1
                break
            trial *= 0.5
        else:
            break  # even a quarter step folds something; stop here

    return accepted


def squareness(mesh: HalfEdgeMesh) -> Tuple[float, float]:
    """``(mean, min)`` squareness over all quads, each in ``[0, 1]``.

    1.0 is a perfect square.  The score is ``1 - residual / half_diagonal``,
    where ``residual`` is the RMS distance from the corners to their best-fit
    square.  Mesh quality here is not cosmetic: the unit-cube-to-quad-prism map
    in the mesh builder is non-rigid, so skewed quads show up directly as
    skewed buildings.
    """
    vx, vy = mesh.vx, mesh.vy
    total = 0.0
    worst = 1.0
    n = 0
    for f in range(mesh.num_faces):
        vs = mesh.face_vertices(f)
        if len(vs) != 4:
            continue
        corners = [(vx[v], vy[v]) for v in vs]
        targets = best_fit_square(corners)
        cx = sum(p[0] for p in corners) * 0.25
        cy = sum(p[1] for p in corners) * 0.25
        mag = math.hypot(targets[0][0] - cx, targets[0][1] - cy)
        if mag < 1e-12:
            worst = 0.0
            n += 1
            continue
        err = 0.0
        for (px, py), (tx, ty) in zip(corners, targets):
            err += (px - tx) ** 2 + (py - ty) ** 2
        residual = math.sqrt(err * 0.25)
        score = max(0.0, 1.0 - residual / mag)
        total += score
        worst = min(worst, score)
        n += 1
    return (total / n if n else 0.0, worst if n else 0.0)


def area_stats(mesh: HalfEdgeMesh) -> Tuple[float, float, float]:
    """``(mean_area, coefficient_of_variation, max/min)`` over the faces.

    The coefficient of variation is the headline number for "are the cells the
    same size": it is dimensionless, so it does not move when the grid is
    rescaled.  The ratio is what a viewer actually notices, since it is the
    largest plot next to the smallest.
    """
    areas = [mesh.signed_area(f) for f in range(mesh.num_faces)]
    if not areas:
        return (0.0, 0.0, 1.0)
    count = len(areas)
    mean = sum(areas) / count
    if mean <= 1e-12:
        return (mean, 0.0, 1.0)
    variance = sum((a - mean) ** 2 for a in areas) / count
    smallest = min(areas)
    ratio = (max(areas) / smallest) if smallest > 1e-12 else float("inf")
    return (mean, math.sqrt(variance) / mean, ratio)


def normalize(mesh: HalfEdgeMesh, edge: float = 1.0) -> None:
    """Centre the mesh on the origin and scale it to a mean edge of ``edge``."""
    nv = mesh.num_vertices
    if not nv:
        return
    cx = sum(mesh.vx) / nv
    cy = sum(mesh.vy) / nv
    current = mesh.mean_edge_length()
    scale = (edge / current) if current > 1e-12 else 1.0
    for v in range(nv):
        mesh.vx[v] = (mesh.vx[v] - cx) * scale
        mesh.vy[v] = (mesh.vy[v] - cy) * scale


def pulls_for_uniformity(amount: float) -> Tuple[float, float]:
    """Map a 0..1 "even cells" dial onto ``(size_pull, area_pull)``.

    Both push the same way and cost the same thing, so exposing them
    separately would just be two dials on one trade-off.  Measured over three
    seeds at 11 rings:

    ====  ======  ==========  ==========
    dial  area cv  max/min    squareness
    ====  ======  ==========  ==========
    0.0     54%      21x         0.88
    0.5     23%     3.8x         0.79
    1.0     15%     2.2x         0.76
    ====  ======  ==========  ==========
    """
    amount = min(1.0, max(0.0, amount))
    return (amount, amount * 1.2)


def relax(
    mesh: HalfEdgeMesh,
    tutte_iters: int = 300,
    square_iters: int = 200,
    step: float = 0.6,
    size_pull: Optional[float] = None,
    area_pull: Optional[float] = None,
    uniformity: float = 0.5,
    boundary_weight: float = 0.75,
    edge: float = 1.0,
) -> Tuple[int, int]:
    """Full embedding pass.  Returns ``(tutte_iters_run, square_iters_run)``.

    ``uniformity`` trades even cell areas against square cells; pass
    ``size_pull`` and ``area_pull`` directly to override it.
    """
    default_size, default_area = pulls_for_uniformity(uniformity)
    if size_pull is None:
        size_pull = default_size
    if area_pull is None:
        area_pull = default_area

    ran_tutte = tutte(mesh, iters=tutte_iters) if tutte_iters > 0 else 0
    normalize(mesh, edge=edge)
    ran_square = (
        square_relax(
            mesh,
            iters=square_iters,
            step=step,
            size_pull=size_pull,
            area_pull=area_pull,
            boundary_weight=boundary_weight,
            target_edge=edge,
        )
        if square_iters > 0
        else 0
    )
    normalize(mesh, edge=edge)
    return (ran_tutte, ran_square)
