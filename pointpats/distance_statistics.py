import warnings
from collections import namedtuple

import geopandas
import numpy
import shapely
from joblib import Parallel, delayed
from scipy import interpolate, spatial

from .geometry import TREE_TYPES
from .geometry import area as _area
from .geometry import build_best_tree as _build_best_tree
from .geometry import k_neighbors as _k_neighbors
from .geometry import max_radius as _max_radius
from .geometry import prepare_hull as _prepare_hull
from .random import poisson

__all__ = [
    "f",
    "g",
    "k",
    "j",
    "l",
    "f_test",
    "g_test",
    "k_test",
    "j_test",
    "l_test",
    "GEstResult",
    "FEstResult",
    "JEstResult",
    "KEstResult",
    "LEstResult",
]

# Sentinel used as the default for edge_correction in k() and l().
# Distinguishes "caller passed None (uncorrected)" from "caller passed nothing
# (compute all three default corrections)".
_NOTSET = object()

GEstResult = namedtuple("GEstResult", ("support", "theo", "raw", "rs", "km", "hanisch"))
FEstResult = namedtuple("FEstResult", ("support", "theo", "raw", "rs", "km", "cs"))
JEstResult = namedtuple("JEstResult", ("support", "theo", "rs", "km", "han", "un"))
KEstResult = namedtuple(
    "KEstResult", ("support", "theo", "border", "isotropic", "translate")
)
LEstResult = namedtuple(
    "LEstResult", ("support", "theo", "border", "isotropic", "translate")
)


def _prepare(coordinates, support, distances, metric, hull):
    """
    prepare the arguments to convert into a standard format
    1. cast the coordinates to a numpy array
    2. precomputed metrics must have distances provided
    3. metrics must be callable or string
    4. warn if distances are specified and metric is not default
    5. make distances a numpy.ndarray
    6. construct the support, accepting:
        - num_steps -> a linspace with len(support) == num_steps
                       from zero to a quarter of the bounding box's smallest side
        - (stop, ) -> a linspace with len(support) == 20
                 from zero to stop
        - (start, stop) -> a linspace with len(support) == 20
                           from start to stop
        - (start, stop, num_steps) -> a linspace with len(support) == num_steps
                                      from start to stop
        - numpy.ndarray -> passed through
    """
    if isinstance(coordinates, geopandas.GeoDataFrame | geopandas.GeoSeries):
        coordinates = shapely.get_coordinates(coordinates.geometry)

    # cast to coordinate array
    if isinstance(coordinates, TREE_TYPES):
        tree = coordinates
        coordinates = tree.data
    else:
        coordinates = numpy.asarray(coordinates)
    hull = _prepare_hull(coordinates, hull)

    # evaluate distances
    if (distances is None) and metric == "precomputed":
        raise ValueError(
            "If metric =`precomputed` then distances must"
            " be provided as a (n,n) numpy array."
        )
    if not (isinstance(metric, str) or callable(metric)):
        raise TypeError(
            f"`metric` argument must be callable or a string. Recieved: {metric}"
        )
    if distances is not None and metric != "euclidean":
        warnings.warn(
            "Distances were provided. The specified metric will be ignored."
            " To use precomputed distances with a custom distance metric,"
            " do not specify a `metric` argument.",
            stacklevel=2,
        )
        metric = "euclidean"

    if support is None:
        support = 20

    if isinstance(support, int):  # if just n_steps, use the max nnd
        # this is O(n log n) for kdtrees & balltrees
        tmp_tree = _build_best_tree(coordinates, metric=metric)
        max_dist = _k_neighbors(tmp_tree, coordinates, 1)[0].max()
        support = numpy.linspace(0, max_dist, num=support)
    # otherwise, we need to build it using (start, stop, step) semantics
    elif isinstance(support, tuple):
        if len(support) == 1:  # assuming this is with zero implicit start
            support = numpy.linspace(0, support[0], num=20)  # default support n bins
        elif len(support) == 2:
            support = numpy.linspace(*support, num=20)  # default support n bins
        elif len(support) == 3:
            support = numpy.linspace(support[0], support[1], num=support[2])
    else:  # try to use it as is
        try:
            support = numpy.asarray(support)
        except:  # noqa: E722 - bare `except`
            raise TypeError(
                "`support` must be a tuple (either (start, stop, step), (start, stop) "
                "or (stop,)), an int describing the number of breaks to use to evalute "
                "the function, or an iterable containing the breaks to use to evaluate "
                f"the function. Received object of type {type(support)}: {support}"
            ) from None

    return coordinates, support, distances, metric, hull


def _hull_to_poly(hull_prepared):
    """Convert a prepared hull (bbox array, ConvexHull, or shapely geometry) to a
    shapely polygon, required for boundary-distance computation in erosion correction.
    """
    if isinstance(hull_prepared, shapely.Geometry):
        return hull_prepared
    if isinstance(hull_prepared, numpy.ndarray):
        return shapely.box(*hull_prepared)
    if isinstance(hull_prepared, spatial.ConvexHull):
        pts = hull_prepared.points[hull_prepared.vertices]
        return shapely.from_wkt(
            shapely.to_wkt(shapely.convex_hull(shapely.multipoints(pts)))
        )
    raise ValueError(
        "Edge correction with erosion requires a hull that can be converted to a "
        "shapely Polygon. Provide hull as a shapely Polygon, a bounding box array "
        "[xmin, ymin, xmax, ymax], or use hull='convex' or hull='alpha'."
    )


# Upper bound on circle-edge pairs handled at once by _circle_fraction_inside.
# About 20 float64 intermediates of this length are alive at once, so peak
# memory stays near 10 MB however many circles or window vertices there are.
_CIRCLE_CHUNK_ELEMENTS = 50_000


# Tolerance on the edge parameter t when intersecting circles with edges.
_T_TOL = 1e-9

# Metric names whose distances are Euclidean, as the isotropic correction needs.
_EUCLIDEAN_METRICS = ("euclidean", "l2", "minkowski")


def _circle_fraction_inside(centres, radii, poly):
    """Exact fraction of each circle's circumference lying inside `poly`.

    For circle k (centre ``centres[k]``, radius ``radii[k]``) the circle is cut
    at its intersections with the polygon's edges (holes included); each
    resulting arc is inside or outside as a whole, decided by its midpoint.

    Only edges whose bounding box overlaps the circle's bounding box can cross
    it, so an STRtree over the edges supplies the candidate circle-edge pairs.
    These are processed in chunks of whole circles holding at most
    ``_CIRCLE_CHUNK_ELEMENTS`` pairs (a single circle may exceed it) to bound
    memory.

    Returns an array of fractions in [0, 1], shaped like ``radii``.
    """
    centres = numpy.asarray(centres, dtype=float).reshape(-1, 2)
    radii = numpy.asarray(radii, dtype=float).ravel()
    rings = [numpy.asarray(poly.exterior.coords)] + [
        numpy.asarray(ring.coords) for ring in poly.interiors
    ]
    seg_a = numpy.vstack([ring[:-1] for ring in rings])  # (E, 2)
    seg_b = numpy.vstack([ring[1:] for ring in rings])
    keep = (seg_a != seg_b).any(axis=1)  # drop zero-length edges
    seg_a, seg_b = seg_a[keep], seg_b[keep]

    tree = shapely.STRtree(shapely.linestrings(numpy.stack([seg_a, seg_b], axis=1)))
    lo, hi = centres - radii[:, None], centres + radii[:, None]
    circ, edge = tree.query(shapely.box(lo[:, 0], lo[:, 1], hi[:, 0], hi[:, 1]))
    order = numpy.argsort(circ, kind="stable")
    circ, edge = circ[order], edge[order]
    pair_end = numpy.cumsum(numpy.bincount(circ, minlength=len(radii)))

    fraction = numpy.empty(len(radii))
    first = 0
    while first < len(radii):
        pair_start = pair_end[first - 1] if first else 0
        stop = numpy.searchsorted(
            pair_end, pair_start + _CIRCLE_CHUNK_ELEMENTS, side="right"
        )
        stop = min(max(stop, first + 1), len(radii))
        pairs = slice(pair_start, pair_end[stop - 1])
        fraction[first:stop] = _circle_fraction_inside_chunk(
            centres[first:stop],
            radii[first:stop],
            circ[pairs] - first,
            seg_a[edge[pairs]],
            seg_b[edge[pairs]] - seg_a[edge[pairs]],
            poly,
        )
        first = stop
    return fraction


def _circle_fraction_inside_chunk(centres, radii, circ, seg_a, seg_ab, poly):
    """`_circle_fraction_inside` for one chunk of circles.

    ``circ[m]`` is the (chunk-local) circle of candidate pair m, whose edge
    starts at ``seg_a[m]`` with direction ``seg_ab[m]``.
    """
    n_circ = len(radii)
    # Intersections of circle and edge: |a + t*ab - c|^2 = rho^2, 0 <= t <= 1.
    f = seg_a - centres[circ]
    qa = (seg_ab**2).sum(axis=1)
    qb = 2.0 * (f * seg_ab).sum(axis=1)
    qc = (f**2).sum(axis=1) - radii[circ] ** 2
    disc = qb**2 - 4.0 * qa * qc
    root = numpy.sqrt(numpy.maximum(disc, 0.0))
    hit_circ, hit_ang = [], []
    for sign in (-1.0, 1.0):
        t = (-qb + sign * root) / (2.0 * qa)
        # A crossing at a vertex lies at t = 1 on one edge and t = 0 on the
        # next; rounding can push it just outside [0, 1] on both, losing it.
        # Accept a small tolerance: an extra (duplicate or spurious) cut only
        # splits an arc in two, which never changes the fraction, whereas a
        # missed cut misclassifies a whole arc.
        hit = (disc >= 0) & (t >= -_T_TOL) & (t <= 1 + _T_TOL)
        px = f[hit, 0] + t[hit] * seg_ab[hit, 0]
        py = f[hit, 1] + t[hit] * seg_ab[hit, 1]
        hit_circ.append(circ[hit])
        hit_ang.append(numpy.arctan2(py, px))
    cid = numpy.concatenate(hit_circ)
    ang = numpy.concatenate(hit_ang)
    order = numpy.lexsort((ang, cid))  # by circle, then angle around it
    cid, ang = cid[order], ang[order]
    n_cuts = numpy.bincount(cid, minlength=n_circ)

    fraction = numpy.empty(n_circ)
    # Circles that never meet the boundary are entirely inside or outside.
    uncut = n_cuts == 0
    if uncut.any():
        probe_x = centres[uncut, 0] + radii[uncut]
        fraction[uncut] = shapely.contains_xy(poly, probe_x, centres[uncut, 1])
    cut = ~uncut
    if cut.any():
        # Arc k runs from crossing k to the next crossing on the same circle;
        # a circle's last arc wraps round to its first crossing + 2*pi.
        group_start = numpy.cumsum(n_cuts) - n_cuts
        k = numpy.arange(len(ang))
        last = k == group_start[cid] + n_cuts[cid] - 1
        nxt = numpy.where(last, group_start[cid], numpy.minimum(k + 1, len(ang) - 1))
        span = ang[nxt] + numpy.where(last, 2.0 * numpy.pi, 0.0) - ang
        mid = ang + span / 2.0
        mx = centres[cid, 0] + radii[cid] * numpy.cos(mid)
        my = centres[cid, 1] + radii[cid] * numpy.sin(mid)
        inside = shapely.contains_xy(poly, mx, my)
        arc_in = numpy.bincount(cid, weights=span * inside, minlength=n_circ)
        fraction[cut] = arc_in[cut] / (2.0 * numpy.pi)
    return fraction


def _isotropic_pair_weights(
    coordinates, poly, rows, cols, pair_distances, maxweight=100.0
):
    """Ripley's isotropic edge-correction weights for ordered point pairs.

    For each unordered pair (i, j) at distance d, returns ``(e_ij, e_ji)`` where
    ``e_ij = 1 / (fraction of the circle centred at x_i with radius d that lies
    inside the window)``, capped at `maxweight` (as in spatstat's
    ``edge.Ripley``). Circles that cannot reach the boundary (d <= distance from
    the centre to the boundary) have weight 1 and need no geometry.
    """
    shapely_pts = shapely.points(coordinates[:, 0], coordinates[:, 1])
    dist_to_boundary = shapely.distance(shapely_pts, poly.boundary)
    centres = numpy.concatenate([rows, cols])
    radii = numpy.concatenate([pair_distances, pair_distances])
    weights = numpy.ones(len(radii))
    crosses = radii > dist_to_boundary[centres]
    if crosses.any():
        frac = _circle_fraction_inside(
            coordinates[centres[crosses]], radii[crosses], poly
        )
        with numpy.errstate(divide="ignore"):
            weights[crosses] = numpy.minimum(1.0 / frac, maxweight)
    n_pairs = len(pair_distances)
    return weights[:n_pairs], weights[n_pairs:]


def _translate_pair_weights(coordinates, poly, area, pair_mask=None):
    """Per-pair translation weights for the translation edge correction.

    For each unordered pair (i, j), the weight is area(W)² / area(W ∩ (W + h_ij))
    where h_ij = x_j - x_i. If the overlap has zero area (only possible in
    degenerate cases, e.g. points on opposite corners), the pair is left
    uncorrected: weight = area(W).

    Parameters
    ----------
    pair_mask : numpy.ndarray of bool, optional
        Aligned with scipy pdist output. Weights are computed only for pairs
        where it is True; other entries are NaN. Use it to skip pairs that are
        farther apart than any support value.

    Returns a 1-D array of shape (n*(n-1)//2,) aligned with scipy pdist output.
    """
    n = len(coordinates)
    rows, cols = numpy.triu_indices(n, k=1)
    weights = numpy.full(len(rows), numpy.nan)
    if pair_mask is not None:
        rows, cols = rows[pair_mask], cols[pair_mask]
    n_pairs = len(rows)
    if n_pairs == 0:
        return weights
    translations = coordinates[cols] - coordinates[rows]  # (n_pairs, 2)

    exterior_coords = numpy.array(poly.exterior.coords)  # (m, 2) — closed ring
    shifted_exterior = exterior_coords[None] + translations[:, None]  # (n_pairs, m, 2)

    interior_rings = list(poly.interiors)
    if not interior_rings:
        shifted_polys = shapely.polygons(shapely.linearrings(shifted_exterior))
    else:
        all_shifted_holes = [
            numpy.array(ring.coords)[None] + translations[:, None]
            for ring in interior_rings
        ]
        shifted_polys = numpy.empty(n_pairs, dtype=object)
        for k_idx in range(n_pairs):
            shell = shapely.linearrings(shifted_exterior[k_idx])
            hole_rings = [shapely.linearrings(sh[k_idx]) for sh in all_shifted_holes]
            shifted_polys[k_idx] = shapely.polygons(shell, hole_rings)

    overlap_areas = shapely.area(shapely.intersection(poly, shifted_polys))
    with numpy.errstate(divide="ignore"):
        pair_weights = numpy.where(overlap_areas > 0, area * area / overlap_areas, area)
    if pair_mask is None:
        return pair_weights
    weights[pair_mask] = pair_weights
    return weights


def _kaplan_meier_cdf(obs_times, events):
    """Kaplan-Meier CDF from (observed_time, event_indicator) pairs.

    obs_times : min(event_time, censoring_time) for each observation
    events    : 1 = event occurred, 0 = censored at obs_time

    Returns unique_event_times and CDF values (1 - survival) at those times.
    """
    obs_times = numpy.asarray(obs_times, dtype=float)
    events = numpy.asarray(events, dtype=int)
    unique_t, n_events = numpy.unique(obs_times[events == 1], return_counts=True)
    if len(unique_t) == 0:
        return numpy.array([], dtype=float), numpy.array([], dtype=float)
    # At risk at t: observations with time >= t (censored at t still at risk).
    sorted_obs = numpy.sort(obs_times)
    n_at_risk = len(sorted_obs) - numpy.searchsorted(sorted_obs, unique_t, side="left")
    survival = numpy.cumprod(1.0 - n_events / n_at_risk)
    return unique_t, 1.0 - survival


def _ecdf(distances, support):
    """Uncorrected estimate of a distance CDF: the fraction of all distances that
    are <= each support value (normalised by every observation, not only those
    within the support range)."""
    sorted_d = numpy.sort(numpy.asarray(distances, dtype=float))
    return numpy.searchsorted(sorted_d, support, side="right") / len(sorted_d)


def _km_estimate(distances, dist_to_boundary, support):
    """Kaplan-Meier (Baddeley & Gill) estimate of a distance CDF at `support`.

    Each distance is censored by its distance to the window boundary. A
    distance no greater than the boundary distance is observed (d <= b),
    otherwise it is right-censored at the boundary distance.
    """
    obs_times = numpy.minimum(distances, dist_to_boundary)
    events = (distances <= dist_to_boundary).astype(int)
    km_times, km_cdf = _kaplan_meier_cdf(obs_times, events)
    return _km_at_support(km_times, km_cdf, support)


def _km_at_support(km_times, km_cdf, support):
    """Evaluate step-function KM CDF at arbitrary support points."""
    if len(km_times) == 0:
        return numpy.zeros(len(support))
    idx = numpy.searchsorted(km_times, support, side="right") - 1
    return numpy.where(idx >= 0, km_cdf[numpy.clip(idx, 0, len(km_cdf) - 1)], 0.0)


def _hanisch_estimate(distances, dist_to_boundary, poly, support):
    """Hanisch-type estimate of a distance CDF at `support` (spatstat ``cs``/``han``).

    Only distances that are fully observed (``d <= b``, i.e. the observation
    lies in the eroded window ``W ⊖ d``) contribute, each weighted by
    ``1 / area(W ⊖ d)``. The estimate is normalised by the total weight of all
    contributing observations, so it reaches 1 at the largest observed distance
    regardless of how far `support` extends. This is the continuous form of
    spatstat's estimator, which bins the distances on its r grid.
    """
    distances = numpy.asarray(distances, dtype=float)
    keep = distances <= dist_to_boundary
    d = distances[keep]
    if d.size == 0:
        return numpy.zeros(len(support))
    unique_d, inverse = numpy.unique(d, return_inverse=True)
    eroded_areas = shapely.area(shapely.buffer(poly, -unique_d))[inverse]
    valid = eroded_areas > 0
    if not valid.any():
        return numpy.zeros(len(support))
    d, w = d[valid], 1.0 / eroded_areas[valid]
    order = numpy.argsort(d)
    d, cum_w = d[order], numpy.cumsum(w[order])
    idx = numpy.searchsorted(d, support, side="right")
    return numpy.where(idx > 0, cum_w[numpy.maximum(idx - 1, 0)], 0.0) / cum_w[-1]


# ------------------------------------------------------------#
# Statistical Functions                                       #
# ------------------------------------------------------------#


def f(
    coordinates,
    support=None,
    distances=None,
    metric="euclidean",
    hull=None,
    edge_correction=_NOTSET,
    rng=None,
    test_points=None,
):
    """Ripley's F function

    The so-called "empty space" function, this is the cumulative density function of
    the distances from a random set of points to the known points in the pattern.

    Parameters
    ----------
    coordinates : geopandas object | numpy.ndarray
        input coordinates to function. Array should be of a shape (n, 2).
    support : tuple of length 1, 2, or 3, int, or numpy.ndarray
        tuple, encoding (stop,), (start, stop), or (start, stop, num)
        int, encoding number of equally-spaced intervals
        numpy.ndarray, used directly within numpy.histogram
    distances : numpy.ndarray
        distances from p random test points to their nearest event in
        ``coordinates``, shaped (n, p) or (p,). Without ``test_points`` they are
        honoured only when ``edge_correction`` is ``None`` (uncorrected), since the
        spatial corrections need the test points' locations; with ``test_points``
        they must be those points' distances and are used by every correction.
    metric : str or callable
        distance metric to use when building search tree
    hull : bounding box, scipy.spatial.ConvexHull, shapely.geometry.Polygon, or None
        the study area geometry. Required for spatial edge corrections.
    edge_correction : None, 'raw', 'rs', 'km', or 'cs'
        edge correction method.

        * ``None`` / ``'raw'``: uncorrected histogram estimator.
        * ``'rs'``: reduced-sample (border) correction — only test points
          further from the boundary than ``r`` contribute at radius ``r``.
        * ``'km'``: spatial Kaplan-Meier — distance to boundary acts as
          a censoring time in a survival-analysis framework.
        * ``'cs'``: Chiu-Stoyan (Hanisch-type) correction, as in spatstat —
          only test points whose empty-space distance is no greater than their
          distance to the boundary (``d(u) <= b(u)``) contribute, each weighted
          by ``1 / area(W ⊖ d(u))``, the area of the window eroded by ``d(u)``.
        * ``'all'``: compute all four corrections and return an ``FEstResult``
          named tuple with fields ``support``, ``theo``, ``raw``, ``rs``, ``km``,
          ``cs``.

        .. deprecated:: 2.7.0
            Omitting ``edge_correction`` is deprecated and raises a
            ``FutureWarning``. The default will change in the next major
            release to return all corrections as an ``FEstResult`` named tuple.
            Pass ``edge_correction=None`` to retain the current uncorrected
            estimator, or ``edge_correction='all'`` to opt in now.
    rng : int, numpy.random.Generator, or None
        Seed or generator for the internal random test points (1000 points drawn
        uniformly in the window). Ignored when ``test_points`` is given.
    test_points : numpy.ndarray of shape (p, 2), optional
        Locations of the empty-space test points. When given they are used by
        every correction instead of drawing random points, so repeated calls
        (e.g. the observed pattern and the simulations in ``f_test``) are
        evaluated at the same locations.

    Returns
    -------
    FEstResult named tuple with fields ``support``, ``theo``, ``raw``, ``rs``,
    ``km``, ``cs`` when ``edge_correction='all'``.
    Otherwise a 2-tuple ``(support, values)`` for the requested correction.
    """
    if edge_correction is _NOTSET:
        warnings.warn(
            "Calling f() without edge_correction is deprecated. "
            "Pass edge_correction=None for the uncorrected estimator (current "
            "behavior), or edge_correction='all' to get all corrections as an "
            "FEstResult named tuple. The default will change to 'all' in the "
            "next major release.",
            FutureWarning,
            stacklevel=2,
        )
        edge_correction = None
    _valid_f = (None, "raw", "rs", "km", "cs", "all")
    if edge_correction not in _valid_f:
        raise ValueError(
            f"edge_correction must be one of {_valid_f[:-1]}. Got {edge_correction!r}"
        )

    coordinates, support, distances, metric, hull_prepared = _prepare(
        coordinates, support, distances, metric, hull
    )
    n = coordinates.shape[0]

    if distances is not None:
        if distances.ndim == 2:
            k_, p_ = distances.shape
            if k_ == p_ == n:
                warnings.warn(
                    f"A full distance matrix is not required for this function, and"
                    f" the input matrix is a square {n},{n} matrix. Only the"
                    f" distances from p random points to their nearest neighbor within"
                    f" the pattern is required, as an {n},p matrix. Assuming the"
                    f" provided distance matrix has rows pertaining to input"
                    f" pattern and columns pertaining to the output points.",
                    stacklevel=2,
                )
                distances = distances.min(axis=0)
            elif k_ == n:
                distances = distances.min(axis=0)
            else:
                raise ValueError(
                    f"Distance matrix should have the same rows as the input"
                    f" coordinates with p columns, where n may be equal to p."
                    f" Received an {k_},{p_} distance matrix for {n} coordinates"
                )
        distances = distances.squeeze()
    if test_points is not None:
        test_points = numpy.asarray(test_points, dtype=float).reshape(-1, 2)
        if distances is not None and len(distances) != len(test_points):
            raise ValueError(
                f"distances has {len(distances)} values but test_points has "
                f"{len(test_points)} points; they must correspond."
            )

    def _test_points_and_distances(known_distances):
        """Test-point locations and their nearest-event distances.

        Uses ``test_points`` (and ``known_distances`` for them, if given), or
        else draws random test points in the window.
        """
        if test_points is not None:
            pts = test_points
            if known_distances is not None:
                return pts, known_distances
        else:
            poly_ = _hull_to_poly(hull_prepared)
            pts = poisson(hull=poly_, size=(1000, 1), rng=rng).squeeze()
        tree = _build_best_tree(coordinates, metric)
        d, _ = tree.query(pts, k=1)
        return pts, numpy.asarray(d).squeeze()

    if edge_correction == "all":
        # ------------------------------------------------------------------ #
        # All corrections: return FEstResult named tuple                      #
        # ------------------------------------------------------------------ #
        poly = _hull_to_poly(hull_prepared)
        # Precomputed distances without locations cannot serve every estimator
        # consistently, so they are used only alongside test_points.
        test_pts, test_dists = _test_points_and_distances(
            distances if test_points is not None else None
        )

        area_w = poly.area
        intensity = n / area_w
        theo = 1.0 - numpy.exp(-intensity * numpy.pi * support**2)

        raw = _ecdf(test_dists, support)

        shapely_test_pts = shapely.points(test_pts[:, 0], test_pts[:, 1])
        dtb_test = shapely.distance(shapely_test_pts, poly.boundary)

        # RS
        f_rs = numpy.zeros(len(support))
        for i, r in enumerate(support):
            guard = dtb_test > r
            n_guard = int(guard.sum())
            if n_guard > 0:
                f_rs[i] = int((guard & (test_dists <= r)).sum()) / n_guard

        # KM
        f_km = _km_estimate(test_dists, dtb_test, support)

        # CS (Chiu-Stoyan)
        f_cs = _hanisch_estimate(test_dists, dtb_test, poly, support)

        return FEstResult(support, theo, raw, f_rs, f_km, f_cs)

    # ------------------------------------------------------------------ #
    # Uncorrected                                                         #
    # ------------------------------------------------------------------ #
    if edge_correction in (None, "raw"):
        if distances is not None:
            return support, _ecdf(distances, support)
        return support, _ecdf(_test_points_and_distances(None)[1], support)

    # ------------------------------------------------------------------ #
    # Spatial corrections — need test point locations                     #
    # ------------------------------------------------------------------ #
    # Precomputed distances alone carry no locations, so without test_points
    # the corrections draw their own test points.
    test_pts, test_dists = _test_points_and_distances(
        distances if test_points is not None else None
    )
    poly = _hull_to_poly(hull_prepared)

    shapely_test_pts = shapely.points(test_pts[:, 0], test_pts[:, 1])
    dtb_test = shapely.distance(shapely_test_pts, poly.boundary)

    if edge_correction == "rs":
        f_values = numpy.zeros(len(support))
        for i, r in enumerate(support):
            guard = dtb_test > r
            n_guard = int(guard.sum())
            if n_guard > 0:
                f_values[i] = int((guard & (test_dists <= r)).sum()) / n_guard
        return support, f_values

    if edge_correction == "km":
        return support, _km_estimate(test_dists, dtb_test, support)

    # edge_correction == "cs"
    return support, _hanisch_estimate(test_dists, dtb_test, poly, support)


def g(
    coordinates,
    support=None,
    distances=None,
    metric="euclidean",
    hull=None,
    edge_correction=_NOTSET,
):
    """Ripley's G function

    The G function is computed from the cumulative density function of the
    nearest neighbor distances between points in the pattern.

    Parameters
    ----------
    coordinates : geopandas object | numpy.ndarray
        input coordinates to function. Array should be of a shape (n, 2).
    support : tuple of length 1, 2, or 3, int, or numpy.ndarray
        tuple, encoding (stop,), (start, stop), or (start, stop, num)
        int, encoding number of equally-spaced intervals
        numpy.ndarray, used directly within numpy.histogram
    distances: numpy.ndarray
        distances from every point in the point to another point in `coordinates`,
        shaped (n, n) or (n,).
    metric: str or callable
        distance metric to use when building search tree
    hull: bounding box, scipy.spatial.ConvexHull, shapely.geometry.Polygon, or None
        the study area geometry. Required for spatial edge corrections.
    edge_correction: None, 'raw', 'rs', 'erosion', 'km', or 'hanisch'
        edge correction method.

        * ``None`` / ``'raw'``: uncorrected histogram estimator.
        * ``'rs'`` / ``'erosion'``: reduced-sample (border) correction — only
          points further from the boundary than ``r`` act as focal points.
          The support is automatically clipped to the erosion threshold.
        * ``'km'``: spatial Kaplan-Meier — the distance to the boundary acts
          as a censoring time in a survival-analysis framework.
        * ``'hanisch'``: Hanisch (1984) correction — only fully observed
          nearest-neighbour distances (``d <= b``, distance to the boundary)
          contribute, each weighted by ``1 / area(W ⊖ d)``, the area of the
          window eroded by ``d``.
        * ``'all'``: compute all corrections and return a ``GEstResult`` named
          tuple with fields ``support``, ``theo``, ``raw``, ``rs``, ``km``,
          ``hanisch``.

        .. deprecated:: 2.7.0
            Omitting ``edge_correction`` is deprecated and raises a
            ``FutureWarning``. The default will change in the next major
            release to return all corrections as a ``GEstResult`` named tuple.
            Pass ``edge_correction=None`` to retain the current uncorrected
            estimator, or ``edge_correction='all'`` to opt in now.

    Returns
    -------
    GEstResult named tuple with fields ``support``, ``theo``, ``raw``, ``rs``,
    ``km``, ``hanisch`` when ``edge_correction='all'``.
    Otherwise a 2-tuple ``(support, values)`` for the requested correction.
    """
    if edge_correction is _NOTSET:
        warnings.warn(
            "Calling g() without edge_correction is deprecated. "
            "Pass edge_correction=None for the uncorrected estimator (current "
            "behavior), or edge_correction='all' to get all corrections as a "
            "GEstResult named tuple. The default will change to 'all' in the "
            "next major release.",
            FutureWarning,
            stacklevel=2,
        )
        edge_correction = None
    _valid_g = (None, "raw", "rs", "erosion", "km", "hanisch", "all", True)
    if edge_correction not in _valid_g:
        raise ValueError(
            f"edge_correction must be one of {_valid_g[:-2]}. Got {edge_correction!r}"
        )

    coordinates, support, distances, metric, hull_prepared = _prepare(
        coordinates, support, distances, metric, hull
    )

    # ------------------------------------------------------------------ #
    # Compute NND                                                         #
    # ------------------------------------------------------------------ #
    if distances is not None:
        if distances.ndim == 2:
            if distances.shape[0] == distances.shape[1] == coordinates.shape[0]:
                warnings.warn(
                    "The full distance matrix is not required for this function,"
                    " only the distance to the nearest neighbor within the pattern."
                    " Computing this and discarding the rest.",
                    stacklevel=2,
                )
                distances = distances.min(axis=1)
            else:
                k, p = distances.shape
                n = coordinates.shape[0]
                raise ValueError(
                    f"Input distance matrix has an invalid shape: {k},{p}."
                    " Distances supplied can either be 2 dimensional square matrices"
                    f" with the same number of rows as `coordinates` ({n}) or"
                    " 1 dimensional and contain the shortest distance from each point."
                )
        elif distances.ndim == 1 and distances.shape[0] != coordinates.shape[0]:
            raise ValueError(
                "Distances are not aligned with coordinates!"
                f" Expected ({coordinates.shape[0]},), received {distances.shape}"
            )
        nnd = distances.squeeze()
    else:
        tree = _build_best_tree(coordinates, metric)
        _dists, _ = _k_neighbors(tree, coordinates, k=1)
        nnd = _dists.squeeze()

    if edge_correction == "all":
        # ------------------------------------------------------------------ #
        # All corrections: return GEstResult named tuple                      #
        # ------------------------------------------------------------------ #
        poly = _hull_to_poly(hull_prepared)
        n = len(coordinates)
        area = _area(poly)
        intensity = n / area
        theo = 1.0 - numpy.exp(-intensity * numpy.pi * support**2)

        # Raw
        raw = _ecdf(nnd, support)

        shapely_pts = shapely.points(coordinates[:, 0], coordinates[:, 1])
        dtb = shapely.distance(shapely_pts, poly.boundary)

        # RS — NaN beyond the erosion threshold
        max_r, _ = _max_radius(poly, points=coordinates, method="erosion_threshold")
        rs_full = numpy.full(len(support), numpy.nan)
        rs_mask = support <= max_r
        rs_vals = numpy.zeros(int(rs_mask.sum()))
        for i, r in enumerate(support[rs_mask]):
            guard = dtb > r
            n_guard = int(guard.sum())
            if n_guard > 0:
                rs_vals[i] = int((guard & (nnd <= r)).sum()) / n_guard
        rs_full[rs_mask] = rs_vals

        # KM
        km_vals = _km_estimate(nnd, dtb, support)

        # Hanisch
        hanisch_vals = _hanisch_estimate(nnd, dtb, poly, support)

        return GEstResult(support, theo, raw, rs_full, km_vals, hanisch_vals)

    # ------------------------------------------------------------------ #
    # Uncorrected                                                         #
    # ------------------------------------------------------------------ #
    if edge_correction in (None, "raw"):
        return support, _ecdf(nnd, support)

    # ------------------------------------------------------------------ #
    # Spatial corrections — need the polygon                              #
    # ------------------------------------------------------------------ #
    poly = _hull_to_poly(hull_prepared)
    shapely_pts = shapely.points(coordinates[:, 0], coordinates[:, 1])
    dtb = shapely.distance(shapely_pts, poly.boundary)

    if edge_correction in ("rs", "erosion", True):
        max_r, _ = _max_radius(poly, points=coordinates, method="erosion_threshold")
        support = support[support <= max_r]
        if len(support) == 0:
            raise ValueError(
                "No support values remain after clipping to the erosion threshold "
                f"(max_radius={max_r:.4g}). "
                "Provide a support that starts below this value."
            )
        g_values = numpy.zeros(len(support))
        for i, r in enumerate(support):
            guard = dtb > r
            n_guard = int(guard.sum())
            if n_guard > 0:
                g_values[i] = int((guard & (nnd <= r)).sum()) / n_guard
        return support, g_values

    if edge_correction == "km":
        return support, _km_estimate(nnd, dtb, support)

    # edge_correction == "hanisch"
    return support, _hanisch_estimate(nnd, dtb, poly, support)


def j(
    coordinates,
    support=None,
    distances=None,
    metric="euclidean",
    hull=None,
    edge_correction=_NOTSET,
    truncate=True,
    rng=None,
    test_points=None,
):
    """Ripley's J function

    The so-called "spatial hazard" function, J(r) = (1 - G(r)) / (1 - F(r)).

    Parameters
    ----------
    coordinates : geopandas object | numpy.ndarray
        input coordinates to function. Array should be of a shape (n, 2).
    support : tuple of length 1, 2, or 3, int, or numpy.ndarray
        tuple, encoding (stop,), (start, stop), or (start, stop, num)
        int, encoding number of equally-spaced intervals
        numpy.ndarray, used directly within numpy.histogram
    distances: tuple of numpy.ndarray
        precomputed distances ``(g_distances, f_distances)``. Honoured only
        when ``edge_correction`` is ``None`` (uncorrected).
    metric: str or callable
        distance metric to use when building search tree
    hull: bounding box, scipy.spatial.ConvexHull, shapely.geometry.Polygon, or None
        the study area geometry. Required for spatial edge corrections.
    edge_correction: None, 'un', 'rs', 'km', or 'han'
        edge correction method.

        * ``None`` / ``'un'``: uncorrected ratio of raw G and F estimates.
        * ``'rs'``: ratio of border-corrected G and F (``rs`` estimators).
        * ``'km'``: ratio of Kaplan-Meier G and F estimates.
        * ``'han'``: hybrid Hanisch/Chiu-Stoyan ratio —
          ``(1 - G_hanisch) / (1 - F_cs)``.
        * ``'all'``: compute all corrections and return a ``JEstResult`` named
          tuple with fields ``support``, ``theo``, ``rs``, ``km``, ``han``,
          ``un``.

        .. deprecated:: 2.7.0
            Omitting ``edge_correction`` is deprecated and raises a
            ``FutureWarning``. The default will change in the next major
            release to return all corrections as a ``JEstResult`` named tuple.
            Pass ``edge_correction=None`` to retain the current uncorrected
            estimator, or ``edge_correction='all'`` to opt in now.
    truncate: bool (default: True)
        when True, truncate the result at the first non-finite value (e.g. where
        F reaches 1).
    rng : int, numpy.random.Generator, or None
        Seed or generator for the random empty-space test points used by F.
        Ignored when ``test_points`` is given.
    test_points : numpy.ndarray of shape (p, 2), optional
        Locations of the empty-space test points for F; see :func:`f`.

    Returns
    -------
    JEstResult named tuple with fields ``support``, ``theo``, ``rs``, ``km``,
    ``han``, ``un`` when ``edge_correction='all'``.
    Otherwise a 2-tuple ``(support, values)`` for the requested correction.
    """
    if edge_correction is _NOTSET:
        warnings.warn(
            "Calling j() without edge_correction is deprecated. "
            "Pass edge_correction=None for the uncorrected estimator (current "
            "behavior), or edge_correction='all' to get all corrections as a "
            "JEstResult named tuple. The default will change to 'all' in the "
            "next major release.",
            FutureWarning,
            stacklevel=2,
        )
        edge_correction = None
    _valid_j = (None, "un", "rs", "km", "han", "all")
    if edge_correction not in _valid_j:
        raise ValueError(
            f"edge_correction must be one of {_valid_j[:-1]}. Got {edge_correction!r}"
        )

    if edge_correction == "all":
        # ------------------------------------------------------------------ #
        # All corrections: return JEstResult named tuple                      #
        # ------------------------------------------------------------------ #
        coords_arr, supp, _, metric_out, hull_prep = _prepare(
            coordinates, support, None, metric, hull
        )
        poly = _hull_to_poly(hull_prep)

        theo = numpy.ones(len(supp))

        g_result = g(
            coords_arr,
            support=supp,
            metric=metric_out,
            hull=poly,
            edge_correction="all",
        )
        f_result = f(
            coords_arr,
            support=supp,
            metric=metric_out,
            hull=poly,
            edge_correction="all",
            rng=rng,
            test_points=test_points,
        )

        def _ratio(gv, fv):
            with numpy.errstate(invalid="ignore", divide="ignore"):
                r = (1.0 - gv) / (1.0 - fv)
            r = numpy.where(numpy.isnan(gv) | numpy.isnan(fv), numpy.nan, r)
            r[(gv >= 1.0) & (fv >= 1.0)] = numpy.nan
            return r

        j_rs = _ratio(g_result.rs, f_result.rs)
        j_km = _ratio(g_result.km, f_result.km)
        j_han = _ratio(g_result.hanisch, f_result.cs)
        j_un = _ratio(g_result.raw, f_result.raw)

        return JEstResult(supp, theo, j_rs, j_km, j_han, j_un)

    # ------------------------------------------------------------------ #
    # Single-correction path                                              #
    # ------------------------------------------------------------------ #
    # Map J correction labels to G and F correction strings
    if edge_correction in (None, "un"):
        g_ec, f_ec = None, None
    elif edge_correction == "rs":
        g_ec, f_ec = "rs", "rs"
    elif edge_correction == "km":
        g_ec, f_ec = "km", "km"
    else:  # "han"
        g_ec, f_ec = "hanisch", "cs"

    if distances is not None:
        g_distances, f_distances = distances
    else:
        g_distances = f_distances = None

    fsupport, fstats = f(
        coordinates,
        support=support,
        distances=f_distances,
        metric=metric,
        hull=hull,
        edge_correction=f_ec,
        rng=rng,
        test_points=test_points,
    )
    gsupport, gstats = g(
        coordinates,
        support=support,
        distances=g_distances,
        metric=metric,
        hull=hull,
        edge_correction=g_ec,
    )

    def _supports_differ(a, b):
        return len(a) != len(b) or not numpy.allclose(a, b)

    if isinstance(support, numpy.ndarray) and _supports_differ(gsupport, support):
        # A corrected G may be undefined past its (clipped) support: NaN, not 1.
        gfunction = interpolate.interp1d(
            gsupport, gstats, fill_value=numpy.nan, bounds_error=False
        )
        gstats = gfunction(support)
        gsupport = support
    if _supports_differ(gsupport, fsupport):
        ffunction = interpolate.interp1d(
            fsupport, fstats, fill_value=numpy.nan, bounds_error=False
        )
        fstats = ffunction(gsupport)
        fsupport = gsupport

    with numpy.errstate(invalid="ignore", divide="ignore"):
        hazard_ratio = (1 - gstats) / (1 - fstats)
    both_zero = (gstats == 1) & (fstats == 1)
    hazard_ratio[both_zero] = numpy.nan
    if truncate:
        result = _truncate(gsupport, hazard_ratio)
        if len(result[1]) != len(hazard_ratio):
            warnings.warn(
                f"requested {support} bins to evaluate the J function, but"
                f" it is not finite from d={gsupport[len(result[0])]:.4f}, meaning only"
                f" {len(result[0])} bins will be used to characterize the J function.",
                stacklevel=2,
            )
        return result
    else:
        return gsupport, hazard_ratio


def k(
    coordinates,
    support=None,
    distances=None,
    metric="euclidean",
    hull=None,
    edge_correction=_NOTSET,
):
    """Ripley's K function

    This function counts the number of pairs of points that are closer than a given
    distance. As d increases, K approaches the number of point pairs.

    Parameters
    ----------
    coordinates : geopandas object | numpy.ndarray
        input coordinates to function. Array should be of a shape (n, 2).
    support : tuple of length 1, 2, or 3, int, or numpy.ndarray
        tuple, encoding (stop,), (start, stop), or (start, stop, num)
        int, encoding number of equally-spaced intervals
        numpy.ndarray, used directly within numpy.histogram
    distances: numpy.ndarray
        precomputed pairwise distances, either as a condensed upper-triangular
        vector (pdist format) shaped (n*(n-1)/2,) or a full square matrix shaped (n, n).
    metric: str or callable
        distance metric to use when building the search tree
    hull: bounding box, scipy.spatial.ConvexHull, shapely.geometry.Polygon, or None
        the study area geometry, used for intensity estimation and (when
        edge_correction is not None) for boundary-distance computation.
    edge_correction: None, 'border', 'isotropic', 'translate', or 'erosion'
        edge correction method.

        * ``None``: uncorrected estimator.
        * ``'border'``: reduced-sample (border) correction. Only points whose distance
          to the study window boundary exceeds r contribute as focal points.
          Alias for ``'erosion'``; the support is clipped to the erosion threshold.
        * ``'isotropic'``: Ripley's isotropic correction. Each ordered pair (i, j)
          with d_ij < r is weighted by e_ij = 1 / (fraction of the circle centred
          at x_i with radius d_ij that lies inside the window), capped at 100 as
          in spatstat; K(r) = area(W) / (n (n - 1)) * sum of e_ij. The fraction is
          computed exactly from the circle's crossings with the window's edges
          (holes count as outside). Requires Euclidean distances: a metric other
          than 'euclidean' (or the aliases 'l2' and 'minkowski') raises
          ValueError unless precomputed distances are given.
        * ``'translate'``: translation correction (Ohser & Stoyan 1981). For each pair
          (i, j) with d_ij < r, the weight is area(W)² / area(W ∩ (W + h_ij))
          where h_ij = x_j − x_i. Pairs whose translation keeps W fully inside
          get weight area(W) (reducing to the uncorrected estimator).
        * ``'erosion'``: identical to ``'border'``
          (guard-point / eroded-window estimator).
        * ``'all'``: compute border, isotropic, and translate corrections and
          return a ``KEstResult`` named tuple with fields ``support``, ``theo``,
          ``border``, ``isotropic``, ``translate``.

        .. deprecated:: 2.7.0
            Omitting ``edge_correction`` is deprecated and raises a
            ``FutureWarning``. The default will change in the next major
            release to return all corrections as a ``KEstResult`` named tuple.
            Pass ``edge_correction=None`` to retain the current uncorrected
            estimator, or ``edge_correction='all'`` to opt in now.

    Returns
    -------
    KEstResult named tuple with fields ``support``, ``theo``, ``border``,
    ``isotropic``, ``translate`` when ``edge_correction='all'``.
    Otherwise a 2-tuple ``(support, values)``.
    """
    if edge_correction is _NOTSET:
        warnings.warn(
            "Calling k() without edge_correction is deprecated. "
            "Pass edge_correction=None for the uncorrected estimator (current "
            "behavior), or edge_correction='all' to get all corrections as a "
            "KEstResult named tuple. The default will change to 'all' in the "
            "next major release.",
            FutureWarning,
            stacklevel=2,
        )
        edge_correction = None

    if edge_correction == "all":
        coordinates_arr, support_arr, distances_out, metric, hull_prepared = _prepare(
            coordinates, support, distances, metric, hull
        )
        poly = _hull_to_poly(hull_prepared)
        theo = numpy.pi * support_arr**2
        max_r, _ = _max_radius(poly, points=coordinates_arr, method="erosion_threshold")
        border_mask = support_arr <= max_r
        border_full = numpy.full(len(support_arr), numpy.nan)
        if border_mask.any():
            _, border_vals = k(
                coordinates_arr,
                support=support_arr[border_mask],
                distances=distances_out,
                metric=metric,
                hull=poly,
                edge_correction="border",
            )
            border_full[border_mask] = border_vals
        if distances is None and metric not in _EUCLIDEAN_METRICS:
            warnings.warn(
                f"The isotropic correction requires Euclidean distances; with "
                f"metric={metric!r} the isotropic field is NaN.",
                UserWarning,
                stacklevel=2,
            )
            k_iso = numpy.full(len(support_arr), numpy.nan)
        else:
            _, k_iso = k(
                coordinates_arr,
                support=support_arr,
                distances=distances_out,
                metric=metric,
                hull=poly,
                edge_correction="isotropic",
            )
        _, k_tra = k(
            coordinates_arr,
            support=support_arr,
            distances=distances_out,
            metric=metric,
            hull=poly,
            edge_correction="translate",
        )
        return KEstResult(
            support=support_arr,
            theo=theo,
            border=border_full,
            isotropic=k_iso,
            translate=k_tra,
        )

    _valid = (None, "border", "isotropic", "translate", "erosion", True)
    if edge_correction not in _valid:
        raise ValueError(
            f"edge_correction must be one of {_valid[:-1]}. Got {edge_correction!r}"
        )
    use_erosion = edge_correction in ("erosion", "border", True)
    use_isotropic = edge_correction == "isotropic"
    use_translate = edge_correction == "translate"

    coordinates, support, distances, metric, hull_prepared = _prepare(
        coordinates, support, distances, metric, hull
    )
    n = coordinates.shape[0]
    upper_tri_n = n * (n - 1) * 0.5

    # Validate and normalise user-supplied distances (shape check only; no copy).
    upper_tri_distances = None
    if distances is not None:
        if distances.ndim == 1:
            if distances.shape[0] != upper_tri_n:
                raise ValueError(
                    f"Shape of inputted distances is not square, nor is the upper "
                    "triangular matrix matching the number of input points. The shape "
                    f"of the input matrix is {distances.shape}, but required shape "
                    f"is ({upper_tri_n},) or ({n},{n})"
                )
            upper_tri_distances = distances
        elif distances.shape[0] == distances.shape[1] == n:
            upper_tri_distances = distances[numpy.triu_indices_from(distances, k=1)]
        else:
            raise ValueError(
                f"Shape of inputted distances is not square, nor is the upper "
                "triangular matrix matching the number of input points. The shape "
                f"of the input matrix is {distances.shape}, but required shape "
                f"is ({upper_tri_n},) or ({n},{n})"
            )

    if use_erosion:
        poly = _hull_to_poly(hull_prepared)

        max_r, _ = _max_radius(poly, points=coordinates, method="erosion_threshold")
        support = support[support <= max_r]
        if len(support) == 0:
            raise ValueError(
                "No support values remain after clipping to the erosion threshold "
                f"(max_radius={max_r:.4g}). "
                "Provide a support that starts below this value."
            )

        shapely_pts = shapely.points(coordinates[:, 0], coordinates[:, 1])
        dist_to_boundary = shapely.distance(shapely_pts, poly.boundary)
        area = _area(poly)

        # Erosion estimator: K(r) = (A / (|guard(r)| × n)) × Σ_{i∈guard} #{j: d_ij < r}
        # where guard(r) = {i : dist_to_boundary[i] > r}
        k_values = numpy.zeros(len(support))

        if upper_tri_distances is not None:
            # User supplied precomputed distances: work from the condensed vector
            # without expanding it to a full n×n matrix.  Each undirected pair
            # (i, j) stored at condensed index k contributes once per guard
            # endpoint: guard[i] means i is a focal point counting j as a
            # neighbour, and guard[j] means j is a focal point counting i.
            rows, cols = numpy.triu_indices(n, k=1)
            for i, r in enumerate(support):
                guard = dist_to_boundary > r
                n_guard = int(guard.sum())
                if n_guard > 0:
                    within_r = upper_tri_distances < r
                    weight = guard[rows].astype(numpy.int8) + guard[cols].astype(
                        numpy.int8
                    )
                    k_values[i] = (area / (n_guard * n)) * int(
                        (weight * within_r).sum()
                    )
        else:
            # No precomputed distances: query a radius tree so we never build
            # the O(n²) condensed vector at all.
            tree = _build_best_tree(coordinates, metric)
            for i, r in enumerate(support):
                guard = dist_to_boundary > r
                n_guard = int(guard.sum())
                if n_guard > 0 and r > 0:  # no pair has d < 0, so K(0) = 0
                    guard_coords = coordinates[guard]
                    # Radius queries count d <= radius; querying just below r
                    # counts d < r, matching every other K estimator here.
                    r_open = numpy.nextafter(r, -numpy.inf)
                    if hasattr(tree, "query_radius"):  # sklearn KDTree / BallTree
                        counts = tree.query_radius(
                            guard_coords, r_open, count_only=True
                        )
                    else:  # scipy KDTree / Arc_KDTree
                        counts = numpy.asarray(
                            tree.query_ball_point(
                                guard_coords, r_open, return_length=True
                            )
                        )
                    # Each guard point matches itself; subtract to get neighbours only.
                    k_values[i] = (area / (n_guard * n)) * (int(counts.sum()) - n_guard)

        return support, k_values

    if use_isotropic:
        if upper_tri_distances is None and metric not in _EUCLIDEAN_METRICS:
            raise ValueError(
                "The isotropic correction weights pairs by circles in the plane, so "
                f"it requires Euclidean distances; got metric={metric!r}. Use "
                "metric='euclidean' or pass precomputed Euclidean distances."
            )
        poly = _hull_to_poly(hull_prepared)
        area = _area(poly)
        # Only pairs closer than the largest support value can contribute.
        if upper_tri_distances is not None:
            rows, cols = numpy.triu_indices(n, k=1)
            close = upper_tri_distances < support.max()
            rows, cols = rows[close], cols[close]
            pair_d = upper_tri_distances[close]
        else:
            pairs = spatial.cKDTree(coordinates).query_pairs(
                support.max(), output_type="ndarray"
            )
            rows, cols = pairs[:, 0], pairs[:, 1]
            pair_d = numpy.linalg.norm(coordinates[rows] - coordinates[cols], axis=1)
        e_ij, e_ji = _isotropic_pair_weights(coordinates, poly, rows, cols, pair_d)
        pair_w = e_ij + e_ji
        # K(r) = |W| / (n (n - 1)) * sum over ordered pairs with d_ij < r of e_ij
        k_values = numpy.array([pair_w[pair_d < r].sum() for r in support]) * (
            area / (n * (n - 1))
        )
        return support, k_values

    if use_translate:
        poly = _hull_to_poly(hull_prepared)
        area = _area(poly)
        if upper_tri_distances is None:
            upper_tri_distances = spatial.distance.pdist(coordinates, metric=metric)
        # Only pairs closer than the largest support value can contribute.
        w_pairs = _translate_pair_weights(
            coordinates, poly, area, pair_mask=upper_tri_distances < support.max()
        )
        k_values = numpy.zeros(len(support))
        for j_idx, r in enumerate(support):
            within_r = upper_tri_distances < r
            k_values[j_idx] = (2.0 / (n * (n - 1))) * w_pairs[within_r].sum()
        return support, k_values

    # Non-erosion path: condensed pairwise distances.
    if upper_tri_distances is None:
        upper_tri_distances = spatial.distance.pdist(coordinates, metric=metric)
    n_pairs_less_than_d = (upper_tri_distances < support.reshape(-1, 1)).sum(axis=1)
    # K(r) = |W| / (n (n - 1)) * #{ordered pairs with d_ij < r}, matching spatstat.
    k_estimate = 2 * n_pairs_less_than_d * _area(hull_prepared) / (n * (n - 1))
    return support, k_estimate


def l(  # noqa: E743 - Ambiguous function name
    coordinates,
    support=None,
    permutations=9999,  # noqa: ARG001  -- Unused function argument
    distances=None,
    metric="euclidean",
    hull=None,
    edge_correction=_NOTSET,
    linearized=False,
):
    """Ripley's L function

    This is a scaled and shifted version of the K function that accounts for the K
    function's increasing expected value as distances increase. This means that the
    L function, for a completely random pattern, should be close to zero at all
    distance values in the support.

    Parameters
    ----------
    coordinates : geopandas object | numpy.ndarray.
        input coordinates to function. Array should be of a shape (n, 2).
    support : tuple of length 1, 2, or 3, int, or numpy.ndarray
        tuple, encoding (stop,), (start, stop), or (start, stop, num)
        int, encoding number of equally-spaced intervals
        numpy.ndarray, used directly within numpy.histogram
    distances: numpy.ndarray
        distances from every point in a random point set of size p
        to some point in `coordinates`, shaped (n, p) or (p,).
    metric: str or callable
        distance metric to use when building search tree
    hull: bounding box, scipy.spatial.ConvexHull, shapely.geometry.Polygon, or None
        the study area geometry. Required when edge_correction is not None.
    edge_correction: None, 'border', 'isotropic', 'translate', or 'erosion'
        edge correction method passed through to the underlying K function.

        * ``None``: uncorrected estimator.
        * ``'all'``: compute border, isotropic, and translate corrections and
          return an ``LEstResult`` named tuple with fields ``support``, ``theo``,
          ``border``, ``isotropic``, ``translate``.

        .. deprecated:: 2.7.0
            Omitting ``edge_correction`` is deprecated and raises a
            ``FutureWarning``. The default will change in the next major
            release to return all corrections as an ``LEstResult`` named tuple.
            Pass ``edge_correction=None`` to retain the current uncorrected
            estimator, or ``edge_correction='all'`` to opt in now.
    linearized : bool
        whether or not to subtract l from its expected value (support) at each
        distance bin. This centers the l function on zero for all distances.
        Proposed by Besag (1977)

    Returns
    -------
    LEstResult named tuple with fields ``support``, ``theo``, ``border``,
    ``isotropic``, ``translate`` when ``edge_correction='all'``.
    Otherwise a 2-tuple ``(support, values)``.
    """

    if edge_correction is _NOTSET:
        warnings.warn(
            "Calling l() without edge_correction is deprecated. "
            "Pass edge_correction=None for the uncorrected estimator (current "
            "behavior), or edge_correction='all' to get all corrections as an "
            "LEstResult named tuple. The default will change to 'all' in the "
            "next major release.",
            FutureWarning,
            stacklevel=2,
        )
        edge_correction = None

    if edge_correction == "all":
        k_result = k(
            coordinates,
            support=support,
            distances=distances,
            metric=metric,
            hull=hull,
            edge_correction="all",
        )
        # k_result: KEstResult(support, theo, border, isotropic, translate)
        s = k_result.support
        l_theo = s  # sqrt(pi*r² / pi) = r

        def _sqrt_k(arr):
            return numpy.where(numpy.isnan(arr), numpy.nan, numpy.sqrt(arr / numpy.pi))

        l_bor = _sqrt_k(k_result.border)
        l_iso = _sqrt_k(k_result.isotropic)
        l_tra = _sqrt_k(k_result.translate)
        if linearized:
            return LEstResult(s, numpy.zeros_like(s), l_bor - s, l_iso - s, l_tra - s)
        return LEstResult(s, l_theo, l_bor, l_iso, l_tra)

    support, k_estimate = k(
        coordinates,
        support=support,
        distances=distances,
        metric=metric,
        hull=hull,
        edge_correction=edge_correction,
    )

    _l = numpy.sqrt(k_estimate / numpy.pi)

    if linearized:
        return support, _l - support
    return support, _l


# ------------------------------------------------------------#
# Statistical Tests based on Ripley Functions                 #
# ------------------------------------------------------------#

FtestResult = namedtuple(
    "FtestResult", ("support", "statistic", "pvalue", "simulations")
)
GtestResult = namedtuple(
    "GtestResult", ("support", "statistic", "pvalue", "simulations")
)
JtestResult = namedtuple(
    "JtestResult", ("support", "statistic", "pvalue", "simulations")
)
KtestResult = namedtuple(
    "KtestResult", ("support", "statistic", "pvalue", "simulations")
)
LtestResult = namedtuple(
    "LtestResult", ("support", "statistic", "pvalue", "simulations")
)

_ripley_dispatch = {
    "F": (f, FtestResult),
    "G": (g, GtestResult),
    "J": (j, JtestResult),
    "K": (k, KtestResult),
    "L": (l, LtestResult),
}


def _ripley_test(
    calltype,
    coordinates,
    support=None,
    distances=None,
    metric="euclidean",
    hull=None,
    edge_correction=None,
    keep_simulations=False,
    n_simulations=9999,
    n_jobs=-1,
    **kwargs,
):
    if isinstance(coordinates, geopandas.GeoDataFrame | geopandas.GeoSeries):
        coordinates = shapely.get_coordinates(coordinates.geometry)

    if edge_correction == "all":
        raise ValueError(
            "edge_correction='all' is not supported by the simulation tests; "
            "pass a single edge correction instead."
        )

    stat_function, result_container = _ripley_dispatch.get(calltype)
    core_kwargs = {
        "support": support,
        "metric": metric,
        "edge_correction": edge_correction,
    }
    tree = _build_best_tree(coordinates, metric=metric)
    hull = _prepare_hull(coordinates, hull)
    empty_space_points = None

    # Every statistic is evaluated on the same study window as the simulations.
    core_kwargs["hull"] = hull

    if calltype in ("F", "J"):
        # Empty-space points are drawn once from the window and reused across
        # the observed pattern and all simulations, both for their distances
        # and (for the corrections) their locations.
        empty_space_points = poisson(hull, size=(1000, 1))
        core_kwargs["test_points"] = empty_space_points.reshape(-1, 2)

        if distances is None:
            empty_space_distances, _ = _k_neighbors(tree, empty_space_points, k=1)

            if calltype == "F":
                distances = empty_space_distances.squeeze()
            else:  # calltype == "J"
                n_distances, _ = _k_neighbors(tree, coordinates, k=1)
                distances = (n_distances.squeeze(), empty_space_distances.squeeze())
    core_kwargs.update(**kwargs)

    observed_support, observed_statistic = stat_function(
        coordinates, distances=distances, **core_kwargs
    )

    core_kwargs["support"] = observed_support
    n_observations = coordinates.shape[0]

    # --- PARALLEL SIMULATION BLOCK ---
    if n_simulations <= 0:
        warnings.warn(
            "n_simulations must be positive. No simulations performed.",
            stacklevel=2,
        )
        simulations_array = numpy.empty((0, len(observed_support)))
    else:
        simulations_list = Parallel(n_jobs=n_jobs)(
            delayed(_run_one_ripley_simulation)(
                calltype,
                n_observations,
                hull,
                stat_function,
                metric,
                empty_space_points,
                core_kwargs,
                observed_support,
            )
            for _ in range(n_simulations)
        )
        simulations_array = numpy.array(simulations_list)
    # --- END PARALLEL SIMULATION BLOCK ---

    # --- VECTORIZED P-VALUE CALCULATION ---
    if simulations_array.shape[0] == 0:
        pvalues = numpy.nan * numpy.ones_like(observed_support)
    else:
        # Folded pseudo p-value: the smaller tail, counting ties in both.
        # Simulations whose support was clipped (e.g. erosion corrections)
        # are NaN beyond their range and are excluded bin by bin.
        valid = numpy.isfinite(simulations_array)
        n_valid = valid.sum(axis=0)
        n_upper = ((simulations_array >= observed_statistic) & valid).sum(axis=0)
        n_lower = ((simulations_array <= observed_statistic) & valid).sum(axis=0)
        pvalues = (numpy.minimum(n_upper, n_lower) + 1) / (n_valid + 1)
        # No p-value where there is nothing to compare: no valid simulations,
        # or a non-finite observed statistic (e.g. J beyond where F reaches 1).
        testable = (n_valid > 0) & numpy.isfinite(observed_statistic)
        pvalues = numpy.where(testable, pvalues, numpy.nan)
    # --- END P-VALUE CALCULATION ---

    return result_container(
        observed_support,
        observed_statistic,
        pvalues,
        simulations_array if keep_simulations else None,
    )


def f_test(
    coordinates,
    support=None,
    distances=None,
    metric="euclidean",
    hull=None,
    edge_correction=None,
    keep_simulations=False,
    n_simulations=9999,
    n_jobs=-1,
):
    """Ripley's F function

    The so-called "empty space" function, this is the cumulative density function of
    the distances from a random set of points to the known points in the pattern. When
    the estimated statistic is larger than simulated values at a given distance, then
    the pattern is considered "dispersed" or "regular"

    Parameters
    ----------
    coordinates : geopandas object | numpy.ndarray
        input coordinates to function. Array should be of shape (n, 2).
    support : tuple of length 1, 2, or 3, int, or numpy.ndarray
        tuple, encoding (stop,), (start, stop), or (start, stop, num)
        int, encoding number of equally-spaced intervals
        numpy.ndarray, used directly within numpy.histogram
    distances: numpy.ndarray
        distances from every point in a random point set of size p
        to some point in `coordinates`, shaped (n, p) or (p,)
    metric: str or callable
        distance metric to use when building search tree
    hull: bounding box, scipy.spatial.ConvexHull, shapely.geometry.Polygon
        the hull used to construct a random sample pattern, if distances is None
    edge_correction: bool or str
        whether or not to conduct edge correction. Not yet implemented.
    keep_simulations: bool
        whether or not to keep the simulation envelopes. If so,
        will be returned as the result's simulations attribute
    n_simulations: int
        how many simulations to conduct, assuming that the reference pattern
        has complete spatial randomness.
    n_jobs : int (default: -1)
        The number of CPU cores to use for running the Monte Carlo simulations.
        Simulations are independent and can be run in parallel to significantly
        reduce execution time.

        * If ``n_jobs=-1``, all available CPU cores will be used.
        * If ``n_jobs=1``, the execution will be forced to run sequentially (serially),
          disabling parallel processing. This is often useful for debugging or
          testing purposes.
        * If ``n_jobs>1``, that specific number of cores will be used.

    Returns
    -------
    a named tuple with properties
    - support, the exact distance values used to evalute the statistic
    - statistic, the values of the statistic at each distance
    - pvalue, the percent of simulations that were as extreme as the observed value
    - simulations, the distribution of simulated statistics
        (shaped (n_simulations, n_support_points))
        or None if keep_simulations=False (which is the default)
    """

    return _ripley_test(
        "F",
        coordinates,
        support=support,
        distances=distances,
        metric=metric,
        hull=hull,
        edge_correction=edge_correction,
        keep_simulations=keep_simulations,
        n_simulations=n_simulations,
        n_jobs=n_jobs,
    )


def g_test(
    coordinates,
    support=None,
    distances=None,
    metric="euclidean",
    hull=None,
    edge_correction=None,
    keep_simulations=False,
    n_simulations=9999,
    n_jobs=-1,
):
    """Ripley's G function

    The G function is computed from the cumulative density function of the nearest
    neighbor distances between points in the pattern. When the G function is below
    the simulated values, it suggests dispersion.

    Parameters
    ----------
    coordinates : geopandas object | numpy.ndarray
        input coordinates to function. Array should be of shape (n, 2).
    support : tuple of length 1, 2, or 3, int, or numpy.ndarray
        tuple, encoding (stop,), (start, stop), or (start, stop, num)
        int, encoding number of equally-spaced intervals
        numpy.ndarray, used directly within numpy.histogram
    distances: numpy.ndarray
        distances from every point in a random point set of size p
        to some point in `coordinates`, shaded (n, p) or (p,).
    metric: str or callable
        distance metric to use when building search tree
    hull: bounding box, scipy.spatial.ConvexHull, shapely.geometry.Polygon
        the hull used to construct a random sample pattern, if distances is None
    edge_correction: bool or str
        whether or not to conduct edge correction. Not yet implemented.
    keep_simulations: bool
        whether or not to keep the simulation envelopes. If so,
        will be returned as the result's simulations attribute
    n_simulations: int
        how many simulations to conduct, assuming that the reference pattern
        has complete spatial randomness.
    n_jobs : int (default: -1)
        The number of CPU cores to use for running the Monte Carlo simulations.
        Simulations are independent and can be run in parallel to significantly
        reduce execution time.

        * If ``n_jobs=-1``, all available CPU cores will be used.
        * If ``n_jobs=1``, the execution will be forced to run sequentially (serially),
          disabling parallel processing. This is often useful for debugging or
          testing purposes.
        * If ``n_jobs>1``, that specific number of cores will be used.

    Returns
    -------
    a named tuple with properties
    - support, the exact distance values used to evalute the statistic
    - statistic, the values of the statistic at each distance
    - pvalue, the percent of simulations that were as extreme as the observed value
    - simulations, the distribution of simulated statistics
        (shaped (n_simulations, n_support_points))
        or None if keep_simulations=False (which is the default)
    """
    return _ripley_test(
        "G",
        coordinates,
        support=support,
        distances=distances,
        metric=metric,
        hull=hull,
        edge_correction=edge_correction,
        keep_simulations=keep_simulations,
        n_simulations=n_simulations,
        n_jobs=n_jobs,
    )


def j_test(
    coordinates,
    support=None,
    distances=None,
    metric="euclidean",
    hull=None,
    edge_correction=None,
    truncate=True,
    keep_simulations=False,
    n_simulations=9999,
    n_jobs=-1,
):
    """Ripley's J function

    The so-called "spatial hazard" function, this is a function relating the F and
    G functions. When the J function is consistently below 1, then it indicates
    clustering. When consistently above 1, it suggests dispersion.

    Parameters
    ----------
    coordinates : geopandas object | numpy.ndarray
        input coordinates to function. Array should be of shape (n, 2).
    support : tuple of length 1, 2, or 3, int, or numpy.ndarray
        tuple, encoding (stop,), (start, stop), or (start, stop, num)
        int, encoding number of equally-spaced intervals
        numpy.ndarray, used directly within numpy.histogram
    distances: numpy.ndarray
        distances from every point in a random point set of size p
        to some point in `coordinates`, shaped (n, p) or (p,).
    metric: str or callable
        distance metric to use when building search tree
    hull: bounding box, scipy.spatial.ConvexHull, shapely.geometry.Polygon
        the hull used to construct a random sample pattern, if distances is None
    edge_correction: bool or str
        whether or not to conduct edge correction. Not yet implemented.
    keep_simulations: bool
        whether or not to keep the simulation envelopes. If so,
        will be returned as the result's simulations attribute
    n_simulations: int
        how many simulations to conduct, assuming that the reference pattern
        has complete spatial randomness.
    n_jobs : int (default: -1)
        The number of CPU cores to use for running the Monte Carlo simulations.
        Simulations are independent and can be run in parallel to significantly
        reduce execution time.

        * If ``n_jobs=-1``, all available CPU cores will be used.
        * If ``n_jobs=1``, the execution will be forced to run sequentially (serially),
          disabling parallel processing. This is often useful for debugging or
          testing purposes.
        * If ``n_jobs>1``, that specific number of cores will be used.

    Returns
    -------
    a named tuple with properties
    - support, the exact distance values used to evalute the statistic
    - statistic, the values of the statistic at each distance
    - pvalue, the percent of simulations that were as extreme as the observed value
    - simulations, the distribution of simulated statistics
        (shaped (n_simulations, n_support_points))
        or None if keep_simulations=False (which is the default)
    """
    result = _ripley_test(
        "J",
        coordinates,
        support=support,
        distances=distances,
        metric=metric,
        hull=hull,
        edge_correction=edge_correction,
        keep_simulations=keep_simulations,
        n_simulations=n_simulations,
        n_jobs=n_jobs,
        truncate=False,
    )
    if truncate:
        result_trunc = _truncate(*result)
        result_trunc = JtestResult(*result_trunc)
        if len(result_trunc.statistic) != len(result.statistic):
            warnings.warn(
                f"requested {support} bins to evaluate the J function, but"
                f" it is not finite from"
                f" d={result.support[len(result_trunc.support)]:.4f}, meaning"
                f" only {len(result_trunc.support)} bins will be used to"
                " characterize the J function.",
                stacklevel=2,
            )
        return result_trunc
    return result


def k_test(
    coordinates,
    support=None,
    distances=None,
    metric="euclidean",
    hull=None,
    edge_correction=None,
    keep_simulations=False,
    n_simulations=9999,
    n_jobs=-1,
):
    """Ripley's K function

    This function counts the number of pairs of points that are closer than a given
    distance. As d increases, K approaches the number of point pairs. When the K
    function is below simulated values, it suggests that the pattern is dispersed.

    Parameters
    ----------
    coordinates : geopandas object | numpy.ndarray
        input coordinates to function. Array should be of shape (n, 2).
    support : tuple of length 1, 2, or 3, int, or numpy.ndarray
        tuple, encoding (stop,), (start, stop), or (start, stop, num)
        int, encoding number of equally-spaced intervals
        numpy.ndarray, used directly within numpy.histogram
    distances: numpy.ndarray
        distances from every point in a random point set of size p
        to some point in `coordinates`, shaped (n, p) or (p,).
    metric: str or callable
        distance metric to use when building search tree
    hull: bounding box, scipy.spatial.ConvexHull, shapely.geometry.Polygon
        the hull used to construct a random sample pattern, if distances is None
    edge_correction: bool or str
        whether or not to conduct edge correction. Not yet implemented.
    keep_simulations: bool
        whether or not to keep the simulation envelopes. If so,
        will be returned as the result's simulations attribute
    n_simulations: int
        how many simulations to conduct, assuming that the reference pattern
        has complete spatial randomness.
    n_jobs : int (default: -1)
        The number of CPU cores to use for running the Monte Carlo simulations.
        Simulations are independent and can be run in parallel to significantly
        reduce execution time.

        * If ``n_jobs=-1``, all available CPU cores will be used.
        * If ``n_jobs=1``, the execution will be forced to run sequentially (serially),
          disabling parallel processing. This is often useful for debugging or
          testing purposes.
        * If ``n_jobs>1``, that specific number of cores will be used.

    Returns
    -------
    a named tuple with properties
    - support, the exact distance values used to evalute the statistic
    - statistic, the values of the statistic at each distance
    - pvalue, the percent of simulations that were as extreme as the observed value
    - simulations, the distribution of simulated statistics
        (shaped (n_simulations, n_support_points))
        or None if keep_simulations=False (which is the default)
    """
    return _ripley_test(
        "K",
        coordinates,
        support=support,
        distances=distances,
        metric=metric,
        hull=hull,
        edge_correction=edge_correction,
        keep_simulations=keep_simulations,
        n_simulations=n_simulations,
        n_jobs=n_jobs,
    )


def l_test(
    coordinates,
    support=None,
    distances=None,
    metric="euclidean",
    hull=None,
    edge_correction=None,
    linearized=False,
    keep_simulations=False,
    n_simulations=9999,
    n_jobs=-1,
):
    """Ripley's L function

    This is a scaled and shifted version of the K function that accounts for the K
    function's increasing expected value as distances increase. This means that the L
    function, for a completely random pattern, should be close to zero at all distance
    values in the support. When the L function is negative, this suggests dispersion.

    Parameters
    ----------
    coordinates : geopandas object | numpy.ndarray
        input coordinates to function. Array should be of shape (n, 2).
    support : tuple of length 1, 2, or 3, int, or numpy.ndarray
        tuple, encoding (stop,), (start, stop), or (start, stop, num)
        int, encoding number of equally-spaced intervals
        numpy.ndarray, used directly within numpy.histogram
    distances: numpy.ndarray
        distances from every point in a random point set of size p
        to some point in `coordinates`, shaped (n, p) or (p,).
    metric: str or callable
        distance metric to use when building search tree
    hull: bounding box, scipy.spatial.ConvexHull, shapely.geometry.Polygon
        the hull used to construct a random sample pattern, if distances is None
    edge_correction: bool or str
        whether or not to conduct edge correction. Not yet implemented.
    keep_simulations: bool
        whether or not to keep the simulation envelopes. If so,
        will be returned as the result's simulations attribute
    n_simulations: int
        how many simulations to conduct, assuming that the reference pattern
        has complete spatial randomness.
    n_jobs : int (default: -1)
        The number of CPU cores to use for running the Monte Carlo simulations.
        Simulations are independent and can be run in parallel to significantly
        reduce execution time.

        * If ``n_jobs=-1``, all available CPU cores will be used.
        * If ``n_jobs=1``, the execution will be forced to run sequentially (serially),
          disabling parallel processing. This is often useful for debugging or
          testing purposes.
        * If ``n_jobs>1``, that specific number of cores will be used.

    Returns
    -------
    a named tuple with properties
    - support, the exact distance values used to evalute the statistic
    - statistic, the values of the statistic at each distance
    - pvalue, the percent of simulations that were as extreme as the observed value
    - simulations, the distribution of simulated statistics
        (shaped (n_simulations, n_support_points)) or None if
        keep_simulations=False (which is the default)
    """
    return _ripley_test(
        "L",
        coordinates,
        support=support,
        distances=distances,
        metric=metric,
        hull=hull,
        edge_correction=edge_correction,
        keep_simulations=keep_simulations,
        n_simulations=n_simulations,
        n_jobs=n_jobs,
        linearized=linearized,
    )


def _run_one_ripley_simulation(
    calltype,
    n_observations,
    hull,
    stat_function,
    metric,
    empty_space_points,
    core_kwargs,
    observed_support,
):
    """Run a single Monte Carlo simulation for a Ripley function test."""

    # 1. Generate a random point pattern (CSR)
    random_i = poisson(hull, size=n_observations)
    current_kwargs = core_kwargs.copy()
    current_kwargs["support"] = observed_support

    # 2. Prepare distances for F/J tests
    if calltype in ("F", "J"):
        random_tree = _build_best_tree(random_i, metric)
        empty_distances, _ = random_tree.query(empty_space_points, k=1)

        if calltype == "F":
            current_kwargs["distances"] = empty_distances.squeeze()
        else:  # calltype == 'J':
            n_distances, _ = _k_neighbors(random_tree, random_i, k=1)
            current_kwargs["distances"] = (
                n_distances.squeeze(),
                empty_distances.squeeze(),
            )

    # 3. Calculate the Ripley statistic for the simulated pattern on the
    # observed support. Some corrections (rs/erosion) keep only the support
    # values up to a pattern-dependent threshold; the values are placed in the
    # bins of the support values that remain, and the others are NaN.
    try:
        sim_support, sim_values = stat_function(random_i, **current_kwargs)
    except ValueError as e:
        if "No support values remain" not in str(e):
            raise
        return numpy.full(len(observed_support), numpy.nan)
    sim_values = numpy.asarray(sim_values, dtype=float)
    if len(sim_values) == len(observed_support):
        return sim_values
    aligned = numpy.full(len(observed_support), numpy.nan)
    aligned[numpy.isin(observed_support, sim_support)] = sim_values
    return aligned


def _truncate(support, realizations, *rest):
    is_invalid = numpy.isinf(realizations) | numpy.isnan(realizations)
    first_inv = is_invalid.argmax()
    if not is_invalid.any():
        return support, realizations, *rest
    elif first_inv < len(realizations):
        return (
            support[:first_inv],
            realizations[:first_inv],
            *[r[..., :first_inv] if r is not None else None for r in rest],
        )
