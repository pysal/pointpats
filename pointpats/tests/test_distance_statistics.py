import warnings

import numpy as np
import pytest
import shapely
from scipy import spatial
from shapely.geometry import box

from pointpats import f, g, j, k, l
from pointpats.distance_statistics import (
    FEstResult,
    GEstResult,
    JEstResult,
    KEstResult,
    LEstResult,
)
from pointpats.geometry import max_radius
from pointpats.random import (
    _pairwise_count_kdtree,
    cluster_normal,
    cluster_poisson,
    normal,
    poisson,
)


@pytest.fixture
def hull():
    return box(0, 0, 1, 1)


@pytest.fixture
def rng():
    return np.random.default_rng(42)


# Use a square as a simple hull
square_hull = np.array([[0, 0], [0, 10], [10, 10], [10, 0]])


def test_poisson_output_shape():
    result = poisson(square_hull, intensity=1, size=2, rng=42)
    assert result.shape == (2, 100, 2)  # default is 100 points


def test_normal_output_with_custom_cov():
    cov = np.array([[1, 0.5], [0.5, 2]])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = normal(square_hull, cov=cov, size=(20, 3), rng=42)
    assert result.shape == (3, 20, 2)


def test_normal_sample_covariance_matches_cov():
    # A window far wider than the spread, so rejection at the boundary does not
    # truncate the distribution.
    cov = np.array([[1.0, 0.5], [0.5, 2.0]])
    window = np.array([-50.0, -50.0, 50.0, 50.0])
    pts = normal(window, center=(0.0, 0.0), cov=cov, size=(20_000, 1), rng=0)
    np.testing.assert_allclose(np.cov(pts.T), cov, atol=0.06)


def test_all_points_within_hull_poisson():
    result = poisson(square_hull, size=(10, 2), rng=42)
    for sim in result:
        for x, y in sim:
            assert 0 <= x <= 10 and 0 <= y <= 10


def test_poisson_seed_consistency():
    a = poisson(square_hull, intensity=1, size=2, rng=42)
    b = poisson(square_hull, intensity=1, size=2, rng=42)
    np.testing.assert_allclose(a, b)


def test_cluster_poisson_shapes():
    result = cluster_poisson(square_hull, size=(20, 2), n_seeds=4, rng=123)
    assert result.shape == (2, 20, 2)


def test_cluster_poisson_seed_consistency():
    a = cluster_poisson(square_hull, size=(20, 2), n_seeds=4, rng=123)
    b = cluster_poisson(square_hull, size=(20, 2), n_seeds=4, rng=123)
    np.testing.assert_allclose(a, b)


def test_value_error_on_conflicting_inputs():
    with pytest.raises(ValueError, match="Either intensity or size as"):
        poisson(square_hull, intensity=1.0, size=(10, 2))


def test_cluster_normal_output():
    result = cluster_normal(square_hull, size=(50, 3), n_seeds=5, rng=100)
    assert result.shape == (3, 50, 2)


def test_pairwise_count_kdtree_basic():
    # Create a square of 4 points within 1 unit distance of each other
    points = np.array([[0.0, 0.0], [0.0, 0.5], [0.5, 0.0], [0.5, 0.5]])
    r = 0.75  # should connect all pairs within a 0.75 radius
    count = _pairwise_count_kdtree(points, r)
    assert count == 6  # 4 points, 6 unique pairs


# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def coords_and_poly():
    rng = np.random.default_rng(42)
    coords = rng.uniform(0, 10, (100, 2))
    poly = box(0, 0, 10, 10)
    return coords, poly


# ---------------------------------------------------------------------------
# Ripley's G function tests
# ---------------------------------------------------------------------------


class TestGRaw:
    """Raw (uncorrected) G estimator via edge_correction=None."""

    def test_output_shape_consistent(self, coords_and_poly):
        coords, _ = coords_and_poly
        bins, fracs = g(coords, edge_correction=None)
        assert bins.shape == fracs.shape

    def test_fracs_starts_at_zero(self, coords_and_poly):
        coords, _ = coords_and_poly
        _, fracs = g(coords, edge_correction=None)
        assert fracs[0] == 0.0

    def test_fracs_ends_at_one(self, coords_and_poly):
        coords, _ = coords_and_poly
        _, fracs = g(coords, edge_correction=None)
        assert fracs[-1] == pytest.approx(1.0)

    def test_monotone_non_decreasing(self, coords_and_poly):
        coords, _ = coords_and_poly
        _, fracs = g(coords, edge_correction=None)
        assert np.all(np.diff(fracs) >= 0)

    def test_custom_support_length(self, coords_and_poly):
        coords, _ = coords_and_poly
        bins, fracs = g(coords, support=50, edge_correction=None)
        assert len(bins) == 50
        assert len(fracs) == 50

    def test_precomputed_nnd_1d(self, coords_and_poly):
        coords, _ = coords_and_poly
        tree = spatial.KDTree(coords)
        dists, _ = tree.query(coords, k=2)
        nnd = dists[:, 1]
        bins, fracs = g(coords, distances=nnd, edge_correction=None)
        assert fracs[-1] == pytest.approx(1.0)

    def test_invalid_edge_correction_raises(self, coords_and_poly):
        coords, _ = coords_and_poly
        with pytest.raises(ValueError, match="edge_correction must be one of"):
            g(coords, edge_correction="ripley")

    def test_raw_string_alias(self, coords_and_poly):
        coords, _ = coords_and_poly
        s1, v1 = g(coords, edge_correction=None)
        s2, v2 = g(coords, edge_correction="raw")
        np.testing.assert_array_equal(s1, s2)
        np.testing.assert_array_equal(v1, v2)


class TestGRS:
    """Reduced-sample (border) G estimator via edge_correction='rs'."""

    def test_output_shape_consistent(self, coords_and_poly):
        coords, poly = coords_and_poly
        support, gvals = g(coords, hull=poly, edge_correction="rs")
        assert support.shape == gvals.shape

    def test_starts_at_zero(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, gvals = g(coords, hull=poly, edge_correction="rs")
        assert gvals[0] == 0.0

    def test_values_bounded_in_unit_interval(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, gvals = g(coords, hull=poly, edge_correction="rs")
        assert np.all(gvals >= 0.0)
        assert np.all(gvals <= 1.0)

    def test_support_clipped_to_erosion_threshold(self, coords_and_poly):
        coords, poly = coords_and_poly
        support, _ = g(coords, hull=poly, edge_correction="rs")
        max_r, _ = max_radius(poly, points=coords, method="erosion_threshold")
        assert support[-1] <= max_r + 1e-12

    def test_support_clipped_when_extended_beyond_threshold(self, coords_and_poly):
        coords, poly = coords_and_poly
        max_r, _ = max_radius(poly, points=coords, method="erosion_threshold")
        wide_support = np.linspace(0, max_r * 2, 40)
        eroded_support, _ = g(
            coords, hull=poly, support=wide_support, edge_correction="rs"
        )
        assert eroded_support[-1] <= max_r + 1e-12
        assert len(eroded_support) < len(wide_support)

    def test_with_shapely_polygon_hull(self, coords_and_poly):
        coords, poly = coords_and_poly
        support, gvals = g(coords, hull=poly, edge_correction="rs")
        assert len(support) > 0
        assert len(gvals) > 0

    def test_with_bbox_array_hull(self, coords_and_poly):
        coords, _ = coords_and_poly
        bbox = np.array([0.0, 0.0, 10.0, 10.0])
        support, gvals = g(coords, hull=bbox, edge_correction="rs")
        assert len(support) > 0
        assert np.all(gvals >= 0.0)

    def test_with_convex_hull(self, coords_and_poly):
        coords, _ = coords_and_poly
        ch = spatial.ConvexHull(coords)
        support, gvals = g(coords, hull=ch, edge_correction="rs")
        assert len(support) > 0
        assert np.all(gvals >= 0.0)

    def test_no_explicit_hull_defaults_to_bbox(self, coords_and_poly):
        coords, _ = coords_and_poly
        support, gvals = g(coords, edge_correction="rs")
        assert len(support) > 0
        assert gvals[0] == 0.0

    def test_erosion_alias_matches_rs(self, coords_and_poly):
        coords, poly = coords_and_poly
        s1, v1 = g(coords, hull=poly, edge_correction="rs")
        s2, v2 = g(coords, hull=poly, edge_correction="erosion")
        np.testing.assert_array_equal(s1, s2)
        np.testing.assert_array_equal(v1, v2)

    def test_true_alias_matches_rs(self, coords_and_poly):
        coords, poly = coords_and_poly
        s1, v1 = g(coords, hull=poly, edge_correction="rs")
        s2, v2 = g(coords, hull=poly, edge_correction=True)
        np.testing.assert_array_equal(s1, s2)
        np.testing.assert_array_equal(v1, v2)

    def test_guard_excludes_points_near_boundary(self):
        # Two interior points 0.05 apart, and one point 0.05 from the edge whose
        # nearest neighbour is far away. At r = 0.1 the edge point is not a
        # focal point, so G_rs = 1, while the raw estimate counts it: 2/3.
        coords = np.array([[5.0, 5.0], [5.0, 5.05], [0.05, 2.0]])
        poly = box(0, 0, 10, 10)
        support = np.array([0.0, 0.1])
        _, rs = g(coords, hull=poly, support=support, edge_correction="rs")
        _, raw = g(coords, hull=poly, support=support, edge_correction=None)
        np.testing.assert_allclose(rs, [0.0, 1.0])
        np.testing.assert_allclose(raw, [0.0, 2 / 3])


class TestGKM:
    """Kaplan-Meier G estimator via edge_correction='km'."""

    def test_output_shape_consistent(self, coords_and_poly):
        coords, poly = coords_and_poly
        support, gvals = g(coords, hull=poly, edge_correction="km")
        assert support.shape == gvals.shape

    def test_starts_at_zero(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, gvals = g(coords, hull=poly, edge_correction="km")
        assert gvals[0] == 0.0

    def test_monotone_non_decreasing(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, gvals = g(coords, hull=poly, edge_correction="km")
        assert np.all(np.diff(gvals) >= -1e-12)

    def test_values_bounded(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, gvals = g(coords, hull=poly, edge_correction="km")
        assert np.all(gvals >= 0.0)
        assert np.all(gvals <= 1.0)

    def test_no_hull_defaults_to_bbox(self, coords_and_poly):
        coords, _ = coords_and_poly
        support, gvals = g(coords, edge_correction="km")
        assert len(support) > 0
        assert gvals[0] == 0.0

    def test_precomputed_nnd(self, coords_and_poly):
        coords, poly = coords_and_poly
        tree = spatial.KDTree(coords)
        dists, _ = tree.query(coords, k=2)
        nnd = dists[:, 1]
        support, gvals = g(coords, hull=poly, distances=nnd, edge_correction="km")
        assert np.all(gvals >= 0.0)


class TestGHanisch:
    """Hanisch G estimator via edge_correction='hanisch'."""

    def test_output_shape_consistent(self, coords_and_poly):
        coords, poly = coords_and_poly
        support, gvals = g(coords, hull=poly, edge_correction="hanisch")
        assert support.shape == gvals.shape

    def test_starts_at_zero(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, gvals = g(coords, hull=poly, edge_correction="hanisch")
        assert gvals[0] == 0.0

    def test_values_bounded(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, gvals = g(coords, hull=poly, edge_correction="hanisch")
        assert np.all(gvals >= 0.0)
        assert np.all(gvals <= 1.0 + 1e-12)

    def test_no_hull_defaults_to_bbox(self, coords_and_poly):
        coords, _ = coords_and_poly
        support, gvals = g(coords, edge_correction="hanisch")
        assert len(support) > 0
        assert gvals[0] == 0.0

    def test_monotone_non_decreasing(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, gvals = g(coords, hull=poly, edge_correction="hanisch")
        assert np.all(np.diff(gvals) >= -1e-12)


class TestDefaultBehavior:
    """Omitting edge_correction emits FutureWarning and returns uncorrected 2-tuple."""

    def test_g_warns(self, coords_and_poly):
        coords, poly = coords_and_poly
        with pytest.warns(FutureWarning, match="deprecated"):
            g(coords, hull=poly)

    def test_f_warns(self, coords_and_poly):
        coords, poly = coords_and_poly
        with pytest.warns(FutureWarning, match="deprecated"):
            f(coords, hull=poly, rng=7)

    def test_j_warns(self, coords_and_poly):
        coords, poly = coords_and_poly
        with pytest.warns(FutureWarning, match="deprecated"):
            j(coords, hull=poly, rng=7)

    def test_k_warns(self, coords_and_poly):
        coords, poly = coords_and_poly
        with pytest.warns(FutureWarning, match="deprecated"):
            k(coords, hull=poly)

    def test_l_warns(self, coords_and_poly):
        coords, poly = coords_and_poly
        with pytest.warns(FutureWarning, match="deprecated"):
            l(coords, hull=poly)

    def test_g_default_equals_none(self, coords_and_poly):
        coords, poly = coords_and_poly
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            s_def, v_def = g(coords, hull=poly)
        s_none, v_none = g(coords, hull=poly, edge_correction=None)
        np.testing.assert_array_equal(s_def, s_none)
        np.testing.assert_array_equal(v_def, v_none)

    def test_k_default_equals_none(self, coords_and_poly):
        coords, poly = coords_and_poly
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            s_def, v_def = k(coords, hull=poly)
        s_none, v_none = k(coords, hull=poly, edge_correction=None)
        np.testing.assert_array_equal(s_def, s_none)
        np.testing.assert_array_equal(v_def, v_none)

    def test_none_does_not_warn(self, coords_and_poly):
        coords, poly = coords_and_poly
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            g(coords, hull=poly, edge_correction=None)
            k(coords, hull=poly, edge_correction=None)
        fw = [w for w in caught if issubclass(w.category, FutureWarning)]
        assert len(fw) == 0, (
            f"Unexpected FutureWarnings: {[str(w.message) for w in fw]}"
        )


class TestGDefault:
    """g() with edge_correction='all' returns GEstResult with all corrections."""

    def test_returns_gestresult(self, coords_and_poly):
        coords, poly = coords_and_poly
        result = g(coords, hull=poly, edge_correction="all")
        assert isinstance(result, GEstResult)

    def test_fields_are_arrays(self, coords_and_poly):
        coords, poly = coords_and_poly
        result = g(coords, hull=poly, edge_correction="all")
        for field in GEstResult._fields:
            assert isinstance(getattr(result, field), np.ndarray), field

    def test_all_fields_same_length(self, coords_and_poly):
        coords, poly = coords_and_poly
        support = np.linspace(0, 2, 15)
        result = g(coords, hull=poly, support=support, edge_correction="all")
        for field in GEstResult._fields:
            assert len(getattr(result, field)) == len(support), field

    def test_theo_formula(self, coords_and_poly):
        coords, poly = coords_and_poly
        support = np.linspace(0, 2, 15)
        result = g(coords, hull=poly, support=support, edge_correction="all")
        n = len(coords)
        area = poly.area
        lam = n / area
        expected_theo = 1 - np.exp(-lam * np.pi * support**2)
        np.testing.assert_allclose(result.theo, expected_theo)

    def test_rs_nan_beyond_erosion_threshold(self, coords_and_poly):
        coords, poly = coords_and_poly
        max_r, _ = max_radius(poly, points=coords, method="erosion_threshold")
        support = np.linspace(0, max_r * 1.5, 20)
        result = g(coords, hull=poly, support=support, edge_correction="all")
        beyond = support > max_r
        assert np.all(np.isnan(result.rs[beyond]))

    def test_rs_finite_within_erosion_threshold(self, coords_and_poly):
        coords, poly = coords_and_poly
        max_r, _ = max_radius(poly, points=coords, method="erosion_threshold")
        support = np.linspace(0, max_r * 1.5, 20)
        result = g(coords, hull=poly, support=support, edge_correction="all")
        within = support <= max_r
        assert np.all(np.isfinite(result.rs[within]))

    def test_km_monotone_non_decreasing(self, coords_and_poly):
        coords, poly = coords_and_poly
        result = g(coords, hull=poly, edge_correction="all")
        assert np.all(np.diff(result.km) >= -1e-12)

    def test_all_corrections_bounded(self, coords_and_poly):
        coords, poly = coords_and_poly
        result = g(coords, hull=poly, edge_correction="all")
        assert np.all(result.raw >= 0) and np.all(result.raw <= 1)
        assert np.all(result.km >= 0) and np.all(result.km <= 1)
        assert np.all(result.hanisch >= 0) and np.all(result.hanisch <= 1 + 1e-12)
        finite_rs = result.rs[~np.isnan(result.rs)]
        assert np.all(finite_rs >= 0) and np.all(finite_rs <= 1)

    def test_rs_matches_explicit_rs_call(self, coords_and_poly):
        coords, poly = coords_and_poly
        max_r, _ = max_radius(poly, points=coords, method="erosion_threshold")
        support = np.linspace(0, max_r * 0.9, 10)
        result = g(coords, hull=poly, support=support, edge_correction="all")
        _, rs_explicit = g(coords, hull=poly, support=support, edge_correction="rs")
        np.testing.assert_allclose(result.rs, rs_explicit)

    def test_km_matches_explicit_km_call(self, coords_and_poly):
        coords, poly = coords_and_poly
        support = np.linspace(0, 2, 12)
        result = g(coords, hull=poly, support=support, edge_correction="all")
        _, km_explicit = g(coords, hull=poly, support=support, edge_correction="km")
        np.testing.assert_allclose(result.km, km_explicit)

    def test_hanisch_matches_explicit_hanisch_call(self, coords_and_poly):
        coords, poly = coords_and_poly
        support = np.linspace(0, 2, 12)
        result = g(coords, hull=poly, support=support, edge_correction="all")
        _, han_explicit = g(
            coords, hull=poly, support=support, edge_correction="hanisch"
        )
        np.testing.assert_allclose(result.hanisch, han_explicit)


# ---------------------------------------------------------------------------
# Ripley's F function tests
# ---------------------------------------------------------------------------
# NOTE: f() generates random test points. Use rng=7 (not 42, the coords seed)
# to avoid coincident test points and events which would bias the estimator.


class TestFRaw:
    """Raw (uncorrected) F estimator via edge_correction=None."""

    def test_output_shape_consistent(self, coords_and_poly):
        coords, _ = coords_and_poly
        bins, fracs = f(coords, edge_correction=None)
        assert bins.shape == fracs.shape

    def test_fracs_starts_at_zero(self, coords_and_poly):
        coords, _ = coords_and_poly
        _, fracs = f(coords, edge_correction=None)
        assert fracs[0] == 0.0

    def test_fracs_ends_at_one(self, coords_and_poly):
        # F reaches 1 once the support extends past every test-point distance
        # (the default support, up to the largest NND, may stop short of it).
        coords, _ = coords_and_poly
        _, fracs = f(coords, support=(0.0, 20.0, 30), edge_correction=None, rng=7)
        assert fracs[-1] == pytest.approx(1.0)

    def test_monotone_non_decreasing(self, coords_and_poly):
        coords, _ = coords_and_poly
        _, fracs = f(coords, edge_correction=None)
        assert np.all(np.diff(fracs) >= 0)

    def test_custom_support_length(self, coords_and_poly):
        coords, _ = coords_and_poly
        bins, fracs = f(coords, support=50, edge_correction=None)
        assert len(bins) == 50
        assert len(fracs) == 50

    def test_precomputed_distances(self, coords_and_poly):
        coords, _ = coords_and_poly
        rng_obj = np.random.default_rng(7)
        test_pts = rng_obj.uniform(0, 10, (500, 2))
        tree = spatial.KDTree(coords)
        dists, _ = tree.query(test_pts, k=1)
        bins, fracs = f(coords, distances=dists.squeeze(), edge_correction=None)
        expected = [(dists <= r).mean() for r in bins]
        np.testing.assert_allclose(fracs, expected)

    def test_invalid_edge_correction_raises(self, coords_and_poly):
        coords, _ = coords_and_poly
        with pytest.raises(ValueError, match="edge_correction must be one of"):
            f(coords, edge_correction="ripley")

    def test_raw_string_alias(self, coords_and_poly):
        coords, _ = coords_and_poly
        s1, v1 = f(coords, edge_correction=None, rng=7)
        s2, v2 = f(coords, edge_correction="raw", rng=7)
        np.testing.assert_array_equal(s1, s2)
        np.testing.assert_array_equal(v1, v2)


class TestFRS:
    """Reduced-sample (border) F estimator via edge_correction='rs'."""

    def test_output_shape_consistent(self, coords_and_poly):
        coords, poly = coords_and_poly
        support, fvals = f(coords, hull=poly, edge_correction="rs", rng=7)
        assert support.shape == fvals.shape

    def test_starts_at_zero(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, fvals = f(coords, hull=poly, edge_correction="rs", rng=7)
        assert fvals[0] == 0.0

    def test_values_bounded(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, fvals = f(coords, hull=poly, edge_correction="rs", rng=7)
        assert np.all(fvals >= 0.0)
        assert np.all(fvals <= 1.0)

    def test_monotone_non_decreasing(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, fvals = f(coords, hull=poly, edge_correction="rs", rng=7)
        assert np.all(np.diff(fvals) >= -1e-12)

    def test_no_hull_defaults_to_bbox(self, coords_and_poly):
        coords, _ = coords_and_poly
        support, fvals = f(coords, edge_correction="rs", rng=7)
        assert len(support) > 0
        assert fvals[0] == 0.0

    def test_with_shapely_polygon(self, coords_and_poly):
        coords, poly = coords_and_poly
        support, fvals = f(coords, hull=poly, edge_correction="rs", rng=7)
        assert len(support) > 0 and len(fvals) > 0

    def test_seed_reproducible(self, coords_and_poly):
        coords, poly = coords_and_poly
        s1, v1 = f(coords, hull=poly, edge_correction="rs", rng=7)
        s2, v2 = f(coords, hull=poly, edge_correction="rs", rng=7)
        np.testing.assert_array_equal(v1, v2)


class TestFKM:
    """Kaplan-Meier F estimator via edge_correction='km'."""

    def test_output_shape_consistent(self, coords_and_poly):
        coords, poly = coords_and_poly
        support, fvals = f(coords, hull=poly, edge_correction="km", rng=7)
        assert support.shape == fvals.shape

    def test_starts_at_zero(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, fvals = f(coords, hull=poly, edge_correction="km", rng=7)
        assert fvals[0] == 0.0

    def test_monotone_non_decreasing(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, fvals = f(coords, hull=poly, edge_correction="km", rng=7)
        assert np.all(np.diff(fvals) >= -1e-12)

    def test_values_bounded(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, fvals = f(coords, hull=poly, edge_correction="km", rng=7)
        assert np.all(fvals >= 0.0)
        assert np.all(fvals <= 1.0)

    def test_no_hull_defaults_to_bbox(self, coords_and_poly):
        coords, _ = coords_and_poly
        support, fvals = f(coords, edge_correction="km", rng=7)
        assert len(support) > 0
        assert fvals[0] == 0.0

    def test_seed_reproducible(self, coords_and_poly):
        coords, poly = coords_and_poly
        s1, v1 = f(coords, hull=poly, edge_correction="km", rng=7)
        s2, v2 = f(coords, hull=poly, edge_correction="km", rng=7)
        np.testing.assert_array_equal(v1, v2)


class TestFCS:
    """Chiu-Stoyan F estimator via edge_correction='cs'."""

    def test_output_shape_consistent(self, coords_and_poly):
        coords, poly = coords_and_poly
        support, fvals = f(coords, hull=poly, edge_correction="cs", rng=7)
        assert support.shape == fvals.shape

    def test_starts_at_zero(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, fvals = f(coords, hull=poly, edge_correction="cs", rng=7)
        assert fvals[0] == 0.0

    def test_monotone_non_decreasing(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, fvals = f(coords, hull=poly, edge_correction="cs", rng=7)
        assert np.all(np.diff(fvals) >= -1e-12)

    def test_values_bounded(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, fvals = f(coords, hull=poly, edge_correction="cs", rng=7)
        assert np.all(fvals >= 0.0)
        assert np.all(fvals <= 1.0 + 1e-12)

    def test_no_hull_defaults_to_bbox(self, coords_and_poly):
        coords, _ = coords_and_poly
        support, fvals = f(coords, edge_correction="cs", rng=7)
        assert len(support) > 0
        assert fvals[0] == 0.0

    def test_seed_reproducible(self, coords_and_poly):
        coords, poly = coords_and_poly
        s1, v1 = f(coords, hull=poly, edge_correction="cs", rng=7)
        s2, v2 = f(coords, hull=poly, edge_correction="cs", rng=7)
        np.testing.assert_array_equal(v1, v2)

    def test_hanisch_weights_and_censoring(self):
        # Square 10x10: d=1 -> |W⊖1| = 64, d=2 -> |W⊖2| = 36. The third test
        # point (d=3 > b=1) is censored and must not contribute.
        square = box(0, 0, 10, 10)
        d = np.array([1.0, 2.0, 3.0])
        b = np.array([5.0, 5.0, 1.0])
        values = _ds._hanisch_estimate(d, b, square, np.array([0.5, 1.0, 2.0, 3.0]))
        w1, w2 = 1 / 64, 1 / 36
        np.testing.assert_allclose(values, [0.0, w1 / (w1 + w2), 1.0, 1.0])

    def test_normalisation_independent_of_support(self, coords_and_poly):
        # A support that stops short of the largest distance must not force
        # F_cs to 1 at its last value.
        coords, poly = coords_and_poly
        long = np.linspace(0, 3, 31)
        _, v_long = f(coords, hull=poly, support=long, edge_correction="cs", rng=7)
        _, v_short = f(coords, hull=poly, support=long[:4], edge_correction="cs", rng=7)
        assert v_short[-1] < 1.0
        np.testing.assert_allclose(v_short, v_long[:4])


class TestFDefault:
    """f() with edge_correction='all' returns FEstResult with all corrections."""

    def test_returns_festresult(self, coords_and_poly):
        coords, poly = coords_and_poly
        result = f(coords, hull=poly, rng=7, edge_correction="all")
        assert isinstance(result, FEstResult)

    def test_fields_are_arrays(self, coords_and_poly):
        coords, poly = coords_and_poly
        result = f(coords, hull=poly, rng=7, edge_correction="all")
        for field in FEstResult._fields:
            assert isinstance(getattr(result, field), np.ndarray), field

    def test_all_fields_same_length(self, coords_and_poly):
        coords, poly = coords_and_poly
        support = np.linspace(0, 2, 15)
        result = f(coords, hull=poly, support=support, rng=7, edge_correction="all")
        for field in FEstResult._fields:
            assert len(getattr(result, field)) == len(support), field

    def test_theo_formula(self, coords_and_poly):
        coords, poly = coords_and_poly
        support = np.linspace(0, 2, 15)
        result = f(coords, hull=poly, support=support, rng=7, edge_correction="all")
        n = len(coords)
        area = poly.area
        lam = n / area
        expected_theo = 1 - np.exp(-lam * np.pi * support**2)
        np.testing.assert_allclose(result.theo, expected_theo)

    def test_all_corrections_bounded(self, coords_and_poly):
        coords, poly = coords_and_poly
        result = f(coords, hull=poly, rng=7, edge_correction="all")
        assert np.all(result.raw >= 0) and np.all(result.raw <= 1)
        assert np.all(result.rs >= 0) and np.all(result.rs <= 1)
        assert np.all(result.km >= 0) and np.all(result.km <= 1)
        assert np.all(result.cs >= 0) and np.all(result.cs <= 1 + 1e-12)

    def test_km_monotone(self, coords_and_poly):
        coords, poly = coords_and_poly
        result = f(coords, hull=poly, rng=7, edge_correction="all")
        assert np.all(np.diff(result.km) >= -1e-12)

    def test_rs_matches_explicit_rs_call(self, coords_and_poly):
        coords, poly = coords_and_poly
        support = np.linspace(0, 2, 12)
        result = f(coords, hull=poly, support=support, rng=7, edge_correction="all")
        _, rs_explicit = f(
            coords, hull=poly, support=support, edge_correction="rs", rng=7
        )
        np.testing.assert_allclose(result.rs, rs_explicit)

    def test_km_matches_explicit_km_call(self, coords_and_poly):
        coords, poly = coords_and_poly
        support = np.linspace(0, 2, 12)
        result = f(coords, hull=poly, support=support, rng=7, edge_correction="all")
        _, km_explicit = f(
            coords, hull=poly, support=support, edge_correction="km", rng=7
        )
        np.testing.assert_allclose(result.km, km_explicit)

    def test_cs_matches_explicit_cs_call(self, coords_and_poly):
        coords, poly = coords_and_poly
        support = np.linspace(0, 2, 12)
        result = f(coords, hull=poly, support=support, rng=7, edge_correction="all")
        _, cs_explicit = f(
            coords, hull=poly, support=support, edge_correction="cs", rng=7
        )
        np.testing.assert_allclose(result.cs, cs_explicit)


# ---------------------------------------------------------------------------
# Ripley's J function tests
# ---------------------------------------------------------------------------
# NOTE: j() calls f() internally. Use rng=7 (not 42) to avoid coincident
# test points and events when f() generates its random test points.


class TestJUncorrected:
    """Uncorrected J estimator via edge_correction=None."""

    def test_output_is_tuple(self, coords_and_poly):
        coords, _ = coords_and_poly
        result = j(coords, edge_correction=None)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_output_shape_consistent(self, coords_and_poly):
        coords, _ = coords_and_poly
        support, jvals = j(coords, edge_correction=None)
        assert support.shape == jvals.shape

    def test_values_finite(self, coords_and_poly):
        coords, _ = coords_and_poly
        support, jvals = j(coords, edge_correction=None)
        assert np.all(np.isfinite(jvals))

    def test_raw_alias(self, coords_and_poly):
        coords, _ = coords_and_poly
        s1, v1 = j(coords, edge_correction=None, rng=7)
        s2, v2 = j(coords, edge_correction="un", rng=7)
        np.testing.assert_array_equal(s1, s2)
        np.testing.assert_array_equal(v1, v2)

    def test_invalid_edge_correction_raises(self, coords_and_poly):
        coords, _ = coords_and_poly
        with pytest.raises(ValueError, match="edge_correction must be one of"):
            j(coords, edge_correction="ripley")


class TestJRS:
    """Reduced-sample J estimator via edge_correction='rs'."""

    def test_output_is_tuple(self, coords_and_poly):
        coords, poly = coords_and_poly
        result = j(coords, hull=poly, edge_correction="rs", rng=7)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_output_shape_consistent(self, coords_and_poly):
        coords, poly = coords_and_poly
        support, jvals = j(coords, hull=poly, edge_correction="rs", rng=7)
        assert support.shape == jvals.shape

    def test_values_non_negative(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, jvals = j(coords, hull=poly, edge_correction="rs", rng=7)
        assert np.all(jvals >= 0)

    def test_seed_reproducible(self, coords_and_poly):
        coords, poly = coords_and_poly
        s1, v1 = j(coords, hull=poly, edge_correction="rs", rng=7)
        s2, v2 = j(coords, hull=poly, edge_correction="rs", rng=7)
        np.testing.assert_array_equal(v1, v2)


class TestJKM:
    """Kaplan-Meier J estimator via edge_correction='km'."""

    def test_output_is_tuple(self, coords_and_poly):
        coords, poly = coords_and_poly
        result = j(coords, hull=poly, edge_correction="km", rng=7)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_output_shape_consistent(self, coords_and_poly):
        coords, poly = coords_and_poly
        support, jvals = j(coords, hull=poly, edge_correction="km", rng=7)
        assert support.shape == jvals.shape

    def test_values_non_negative(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, jvals = j(coords, hull=poly, edge_correction="km", rng=7)
        assert np.all(jvals >= 0)

    def test_seed_reproducible(self, coords_and_poly):
        coords, poly = coords_and_poly
        s1, v1 = j(coords, hull=poly, edge_correction="km", rng=7)
        s2, v2 = j(coords, hull=poly, edge_correction="km", rng=7)
        np.testing.assert_array_equal(v1, v2)


class TestJHan:
    """Hybrid Hanisch/CS J estimator via edge_correction='han'."""

    def test_output_is_tuple(self, coords_and_poly):
        coords, poly = coords_and_poly
        result = j(coords, hull=poly, edge_correction="han", rng=7)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_output_shape_consistent(self, coords_and_poly):
        coords, poly = coords_and_poly
        support, jvals = j(coords, hull=poly, edge_correction="han", rng=7)
        assert support.shape == jvals.shape

    def test_values_non_negative(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, jvals = j(coords, hull=poly, edge_correction="han", rng=7)
        assert np.all(jvals >= 0)

    def test_seed_reproducible(self, coords_and_poly):
        coords, poly = coords_and_poly
        s1, v1 = j(coords, hull=poly, edge_correction="han", rng=7)
        s2, v2 = j(coords, hull=poly, edge_correction="han", rng=7)
        np.testing.assert_array_equal(v1, v2)


class TestJDefault:
    """j() with edge_correction='all' returns JEstResult with all corrections."""

    def test_returns_jestresult(self, coords_and_poly):
        coords, poly = coords_and_poly
        result = j(coords, hull=poly, rng=7, edge_correction="all")
        assert isinstance(result, JEstResult)

    def test_fields_are_arrays(self, coords_and_poly):
        coords, poly = coords_and_poly
        result = j(coords, hull=poly, rng=7, edge_correction="all")
        for field in JEstResult._fields:
            assert isinstance(getattr(result, field), np.ndarray), field

    def test_all_fields_same_length(self, coords_and_poly):
        coords, poly = coords_and_poly
        support = np.linspace(0, 1, 10)
        result = j(coords, hull=poly, support=support, rng=7, edge_correction="all")
        for field in JEstResult._fields:
            assert len(getattr(result, field)) == len(support), field

    def test_theo_all_ones(self, coords_and_poly):
        coords, poly = coords_and_poly
        result = j(coords, hull=poly, rng=7, edge_correction="all")
        np.testing.assert_allclose(result.theo, 1.0)

    def test_all_corrections_non_negative(self, coords_and_poly):
        coords, poly = coords_and_poly
        result = j(coords, hull=poly, rng=7, edge_correction="all")
        for field in ("rs", "km", "han", "un"):
            vals = getattr(result, field)
            finite_vals = vals[~np.isnan(vals)]
            assert np.all(finite_vals >= 0), f"{field} has negative values"

    def test_seed_reproducible(self, coords_and_poly):
        coords, poly = coords_and_poly
        support = np.linspace(0, 1, 10)
        r1 = j(coords, hull=poly, support=support, rng=7, edge_correction="all")
        r2 = j(coords, hull=poly, support=support, rng=7, edge_correction="all")
        for field in JEstResult._fields:
            np.testing.assert_array_equal(getattr(r1, field), getattr(r2, field))

    def test_rs_ratio_of_g_rs_and_f_rs(self, coords_and_poly):
        coords, poly = coords_and_poly
        support = np.linspace(0, 1, 8)
        result = j(coords, hull=poly, support=support, rng=7, edge_correction="all")
        gr = g(coords, hull=poly, support=support, edge_correction="all")
        fr = f(coords, hull=poly, support=support, rng=7, edge_correction="all")
        with np.errstate(invalid="ignore", divide="ignore"):
            expected = (1 - gr.rs) / (1 - fr.rs)
        mask = ~(np.isnan(result.rs) | np.isnan(expected))
        np.testing.assert_allclose(result.rs[mask], expected[mask])


# ---------------------------------------------------------------------------
# Ripley's K function tests
# ---------------------------------------------------------------------------


class TestKStandard:
    """Tests for the uncorrected estimator (edge_correction=None)."""

    def test_output_is_tuple_of_two_arrays(self, coords_and_poly):
        coords, _ = coords_and_poly
        support, kvals = k(coords, edge_correction=None)
        assert isinstance(support, np.ndarray)
        assert isinstance(kvals, np.ndarray)
        assert support.shape == kvals.shape

    def test_starts_at_zero(self, coords_and_poly):
        coords, _ = coords_and_poly
        support, kvals = k(coords, edge_correction=None)
        assert kvals[0] == pytest.approx(0.0)

    def test_non_decreasing(self, coords_and_poly):
        coords, _ = coords_and_poly
        _, kvals = k(coords, edge_correction=None)
        assert np.all(np.diff(kvals) >= 0)

    def test_custom_support_length(self, coords_and_poly):
        coords, _ = coords_and_poly
        support, kvals = k(coords, support=30, edge_correction=None)
        assert len(support) == 30

    def test_precomputed_square_distances(self, coords_and_poly):
        coords, _ = coords_and_poly
        full_dists = spatial.distance.cdist(coords, coords)
        support, kvals = k(coords, distances=full_dists, edge_correction=None)
        _, kvals_ref = k(coords, edge_correction=None)
        np.testing.assert_allclose(kvals, kvals_ref)

    def test_precomputed_condensed_distances(self, coords_and_poly):
        coords, _ = coords_and_poly
        pdist = spatial.distance.pdist(coords)
        support, kvals = k(coords, distances=pdist, edge_correction=None)
        _, kvals_ref = k(coords, edge_correction=None)
        np.testing.assert_allclose(kvals, kvals_ref)

    def test_invalid_edge_correction_raises(self, coords_and_poly):
        coords, _ = coords_and_poly
        with pytest.raises(ValueError, match="edge_correction must be one of"):
            k(coords, edge_correction="invalid")


class TestKErosion:
    def test_output_shape_consistent(self, coords_and_poly):
        coords, poly = coords_and_poly
        support, kvals = k(coords, hull=poly, edge_correction="erosion")
        assert support.shape == kvals.shape

    def test_starts_at_zero(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, kvals = k(coords, hull=poly, edge_correction="erosion")
        assert kvals[0] == pytest.approx(0.0)

    def test_values_non_negative(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, kvals = k(coords, hull=poly, edge_correction="erosion")
        assert np.all(kvals >= 0.0)

    def test_support_clipped_to_erosion_threshold(self, coords_and_poly):
        coords, poly = coords_and_poly
        support, _ = k(coords, hull=poly, edge_correction="erosion")
        max_r, _ = max_radius(poly, points=coords, method="erosion_threshold")
        assert support[-1] <= max_r + 1e-12

    def test_support_clipped_when_extended_beyond_threshold(self, coords_and_poly):
        coords, poly = coords_and_poly
        max_r, _ = max_radius(poly, points=coords, method="erosion_threshold")
        wide_support = np.linspace(0, max_r * 2, 40)
        eroded_support, _ = k(
            coords, hull=poly, support=wide_support, edge_correction="erosion"
        )
        assert eroded_support[-1] <= max_r + 1e-12
        assert len(eroded_support) < len(wide_support)

    def test_with_shapely_polygon_hull(self, coords_and_poly):
        coords, poly = coords_and_poly
        support, kvals = k(coords, hull=poly, edge_correction="erosion")
        assert len(support) > 0 and len(kvals) > 0

    def test_with_bbox_array_hull(self, coords_and_poly):
        coords, _ = coords_and_poly
        bbox = np.array([0.0, 0.0, 10.0, 10.0])
        support, kvals = k(coords, hull=bbox, edge_correction="erosion")
        assert np.all(kvals >= 0.0)

    def test_with_convex_hull(self, coords_and_poly):
        coords, _ = coords_and_poly
        ch = spatial.ConvexHull(coords)
        support, kvals = k(coords, hull=ch, edge_correction="erosion")
        assert len(support) > 0 and np.all(kvals >= 0.0)

    def test_no_explicit_hull_defaults_to_bbox(self, coords_and_poly):
        coords, _ = coords_and_poly
        support, kvals = k(coords, edge_correction="erosion")
        assert len(support) > 0 and kvals[0] == pytest.approx(0.0)

    def test_true_alias_matches_erosion_string(self, coords_and_poly):
        coords, poly = coords_and_poly
        s1, v1 = k(coords, hull=poly, edge_correction="erosion")
        s2, v2 = k(coords, hull=poly, edge_correction=True)
        np.testing.assert_array_equal(s1, s2)
        np.testing.assert_array_equal(v1, v2)

    def test_matches_brute_force_guard_sum(self, coords_and_poly):
        # K(r) = |W| / (|guard(r)| n) * sum over guard points i of
        # #{j : d_ij < r}, where guard(r) holds the points more than r from the
        # boundary; only those act as focal points.
        coords, poly = coords_and_poly
        # The support is clipped at the erosion threshold; check what remains.
        support, kvals = k(
            coords, hull=poly, support=np.linspace(0, 2, 9), edge_correction="erosion"
        )
        assert len(support) >= 5
        n = len(coords)
        d = spatial.distance.squareform(spatial.distance.pdist(coords))
        np.fill_diagonal(d, np.inf)
        dtb = shapely.distance(shapely.points(coords), poly.boundary)
        expected = []
        for r in support:
            guard = dtb > r
            assert 0 < guard.sum() < n or r == 0
            expected.append(poly.area / (guard.sum() * n) * (d[guard] < r).sum())
        np.testing.assert_allclose(kvals, expected, rtol=1e-12)

    def test_csr_k_approx_pi_r_squared(self):
        rng = np.random.default_rng(0)
        coords = rng.uniform(0, 20, (300, 2))
        poly = shapely.box(0, 0, 20, 20)
        support, kvals = k(coords, hull=poly, support=15, edge_correction="erosion")
        expected = np.pi * support**2
        mid = len(support) // 2
        np.testing.assert_allclose(kvals[1:mid], expected[1:mid], rtol=0.30)


# ---------------------------------------------------------------------------
# Ripley's L function (erosion via K) tests
# ---------------------------------------------------------------------------


class TestLErosion:
    def test_l_is_sqrt_k_over_pi(self, coords_and_poly):
        coords, poly = coords_and_poly
        s_k, kvals = k(coords, hull=poly, edge_correction="erosion")
        s_l, lvals = l(coords, hull=poly, edge_correction="erosion")
        np.testing.assert_array_equal(s_k, s_l)
        np.testing.assert_allclose(lvals, np.sqrt(kvals / np.pi))

    def test_support_clipped_same_as_k(self, coords_and_poly):
        coords, poly = coords_and_poly
        s_k, _ = k(coords, hull=poly, edge_correction="erosion")
        s_l, _ = l(coords, hull=poly, edge_correction="erosion")
        np.testing.assert_array_equal(s_k, s_l)

    def test_linearized_centers_on_zero_for_csr(self):
        rng = np.random.default_rng(7)
        coords = rng.uniform(0, 20, (300, 2))
        poly = shapely.box(0, 0, 20, 20)
        support, lvals = l(
            coords, hull=poly, edge_correction="erosion", linearized=True
        )
        assert np.abs(lvals).max() < 1.5


# ---------------------------------------------------------------------------
# 'border' correction (alias for 'erosion')
# ---------------------------------------------------------------------------


class TestKBorder:
    def test_border_equals_erosion(self, coords_and_poly):
        coords, poly = coords_and_poly
        max_r, _ = max_radius(poly, points=coords, method="erosion_threshold")
        support = np.linspace(0, max_r * 0.9, 8)
        _, k_bor = k(coords, hull=poly, support=support, edge_correction="border")
        _, k_ero = k(coords, hull=poly, support=support, edge_correction="erosion")
        np.testing.assert_array_equal(k_bor, k_ero)

    def test_output_shape_consistent(self, coords_and_poly):
        coords, poly = coords_and_poly
        support, kvals = k(coords, hull=poly, edge_correction="border")
        assert support.shape == kvals.shape

    def test_values_non_negative(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, kvals = k(coords, hull=poly, edge_correction="border")
        assert np.all(kvals >= 0.0)


# ---------------------------------------------------------------------------
# 'isotropic' correction (exact arc-fraction)
# ---------------------------------------------------------------------------


class TestKIsotropic:
    def test_output_shape_consistent(self, coords_and_poly):
        coords, poly = coords_and_poly
        support, kvals = k(coords, hull=poly, edge_correction="isotropic")
        assert support.shape == kvals.shape

    def test_starts_at_zero(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, kvals = k(coords, hull=poly, edge_correction="isotropic")
        assert kvals[0] == pytest.approx(0.0)

    def test_values_non_negative(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, kvals = k(coords, hull=poly, edge_correction="isotropic")
        assert np.all(kvals >= 0.0)

    def test_non_decreasing(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, kvals = k(coords, hull=poly, edge_correction="isotropic")
        assert np.all(np.diff(kvals) >= 0)

    def test_corrected_geq_uncorrected(self, coords_and_poly):
        coords, poly = coords_and_poly
        support = np.linspace(0, 4, 10)
        _, k_raw = k(coords, hull=poly, support=support, edge_correction=None)
        _, k_iso = k(coords, hull=poly, support=support, edge_correction="isotropic")
        assert np.all(k_iso >= k_raw - 1e-10)

    def test_interior_points_match_uncorrected(self):
        coords = np.array([[5.0, 5.0], [5.5, 5.0], [5.0, 5.5]])
        poly = shapely.box(0, 0, 10, 10)
        support = np.array([0.0, 0.6, 1.0])
        _, k_raw = k(coords, hull=poly, support=support, edge_correction=None)
        _, k_iso = k(coords, hull=poly, support=support, edge_correction="isotropic")
        np.testing.assert_allclose(k_raw, k_iso)

    def test_deterministic(self, coords_and_poly):
        coords, poly = coords_and_poly
        support = np.linspace(0, 4, 10)
        _, k1 = k(coords, hull=poly, support=support, edge_correction="isotropic")
        _, k2 = k(coords, hull=poly, support=support, edge_correction="isotropic")
        np.testing.assert_array_equal(k1, k2)

    def test_precomputed_distances_match_tree(self, coords_and_poly):
        coords, poly = coords_and_poly
        pdist = spatial.distance.pdist(coords)
        support = np.linspace(0, 4, 10)
        _, k_tree = k(coords, hull=poly, support=support, edge_correction="isotropic")
        _, k_pd = k(
            coords,
            hull=poly,
            support=support,
            distances=pdist,
            edge_correction="isotropic",
        )
        np.testing.assert_allclose(k_tree, k_pd, rtol=1e-10)

    def test_csr_k_approx_pi_r_squared(self):
        rng = np.random.default_rng(0)
        coords = rng.uniform(0, 20, (300, 2))
        poly = shapely.box(0, 0, 20, 20)
        support, kvals = k(coords, hull=poly, support=15, edge_correction="isotropic")
        expected = np.pi * support**2
        mid = len(support) // 2
        np.testing.assert_allclose(kvals[1:mid], expected[1:mid], rtol=0.30)

    def test_l_is_sqrt_k_over_pi(self, coords_and_poly):
        coords, poly = coords_and_poly
        support = np.linspace(0, 4, 10)
        _, kvals = k(coords, hull=poly, support=support, edge_correction="isotropic")
        _, lvals = l(coords, hull=poly, support=support, edge_correction="isotropic")
        np.testing.assert_allclose(lvals, np.sqrt(kvals / np.pi))


# ---------------------------------------------------------------------------
# 'translate' correction (translation / Ohser-Stoyan)
# ---------------------------------------------------------------------------


class TestKTranslate:
    def test_output_shape_consistent(self, coords_and_poly):
        coords, poly = coords_and_poly
        support, kvals = k(coords, hull=poly, edge_correction="translate")
        assert support.shape == kvals.shape

    def test_starts_at_zero(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, kvals = k(coords, hull=poly, edge_correction="translate")
        assert kvals[0] == pytest.approx(0.0)

    def test_values_non_negative(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, kvals = k(coords, hull=poly, edge_correction="translate")
        assert np.all(kvals >= 0.0)

    def test_non_decreasing(self, coords_and_poly):
        coords, poly = coords_and_poly
        _, kvals = k(coords, hull=poly, edge_correction="translate")
        assert np.all(np.diff(kvals) >= 0)

    def test_corrected_geq_uncorrected(self, coords_and_poly):
        coords, poly = coords_and_poly
        support = np.linspace(0, 4, 10)
        _, k_raw = k(coords, hull=poly, support=support, edge_correction=None)
        _, k_tra = k(coords, hull=poly, support=support, edge_correction="translate")
        assert np.all(k_tra >= k_raw - 1e-10)

    def test_precomputed_distances_match_computed(self, coords_and_poly):
        coords, poly = coords_and_poly
        pdist = spatial.distance.pdist(coords)
        support = np.linspace(0, 4, 10)
        _, k_tree = k(coords, hull=poly, support=support, edge_correction="translate")
        _, k_pd = k(
            coords,
            hull=poly,
            support=support,
            distances=pdist,
            edge_correction="translate",
        )
        np.testing.assert_allclose(k_tree, k_pd, rtol=1e-10)

    def test_with_bbox_array_hull(self, coords_and_poly):
        coords, _ = coords_and_poly
        bbox = np.array([0.0, 0.0, 10.0, 10.0])
        _, kvals = k(coords, hull=bbox, edge_correction="translate")
        assert np.all(kvals >= 0.0)

    def test_csr_k_approx_pi_r_squared(self):
        rng = np.random.default_rng(0)
        coords = rng.uniform(0, 20, (300, 2))
        poly = shapely.box(0, 0, 20, 20)
        support, kvals = k(coords, hull=poly, support=15, edge_correction="translate")
        expected = np.pi * support**2
        mid = len(support) // 2
        np.testing.assert_allclose(kvals[1:mid], expected[1:mid], rtol=0.30)

    def test_l_is_sqrt_k_over_pi(self, coords_and_poly):
        coords, poly = coords_and_poly
        support = np.linspace(0, 4, 10)
        _, kvals = k(coords, hull=poly, support=support, edge_correction="translate")
        _, lvals = l(coords, hull=poly, support=support, edge_correction="translate")
        np.testing.assert_allclose(lvals, np.sqrt(kvals / np.pi))


class TestKDefault:
    """Tests for k() called with edge_correction='all'
    — the all-three-corrections mode.
    """

    @pytest.fixture
    def default_result(self, coords_and_poly):
        coords, poly = coords_and_poly
        max_r, _ = max_radius(poly, points=coords, method="erosion_threshold")
        support = np.linspace(0, max_r * 1.5, 20)
        return k(coords, hull=poly, support=support, edge_correction="all"), support

    def test_returns_kestresult(self, coords_and_poly):
        coords, poly = coords_and_poly
        result = k(coords, hull=poly, edge_correction="all")
        assert isinstance(result, KEstResult)

    def test_fields_are_arrays(self, default_result):
        result, _ = default_result
        for field in ("support", "theo", "isotropic", "translate"):
            assert isinstance(getattr(result, field), np.ndarray)
        assert isinstance(result.border, np.ndarray)

    def test_support_length_consistent(self, default_result):
        result, support = default_result
        assert len(result.support) == len(support)
        assert len(result.theo) == len(support)
        assert len(result.border) == len(support)
        assert len(result.isotropic) == len(support)
        assert len(result.translate) == len(support)

    def test_theo_equals_pi_r_squared(self, default_result):
        result, _ = default_result
        np.testing.assert_allclose(result.theo, np.pi * result.support**2)

    def test_border_nan_beyond_erosion_threshold(self, coords_and_poly):
        coords, poly = coords_and_poly
        max_r, _ = max_radius(poly, points=coords, method="erosion_threshold")
        support = np.linspace(0, max_r * 1.5, 20)
        result = k(coords, hull=poly, support=support, edge_correction="all")
        beyond = support > max_r
        assert np.all(np.isnan(result.border[beyond]))
        within = support <= max_r
        assert np.all(np.isfinite(result.border[within]))

    def test_iso_and_translate_fully_defined(self, default_result):
        result, _ = default_result
        assert not np.isnan(result.isotropic).any()
        assert not np.isnan(result.translate).any()

    def test_all_corrections_non_negative(self, default_result):
        result, _ = default_result
        assert np.all(result.theo >= 0)
        assert np.all(result.isotropic >= 0)
        assert np.all(result.translate >= 0)
        within_r = ~np.isnan(result.border)
        assert np.all(result.border[within_r] >= 0)

    def test_border_matches_explicit_border_call(self, coords_and_poly):
        coords, poly = coords_and_poly
        max_r, _ = max_radius(poly, points=coords, method="erosion_threshold")
        support = np.linspace(0, max_r * 0.9, 10)
        result = k(coords, hull=poly, support=support, edge_correction="all")
        _, k_bor = k(coords, hull=poly, support=support, edge_correction="border")
        np.testing.assert_allclose(result.border, k_bor)

    def test_iso_matches_explicit_isotropic_call(self, coords_and_poly):
        coords, poly = coords_and_poly
        max_r, _ = max_radius(poly, points=coords, method="erosion_threshold")
        support = np.linspace(0, max_r * 0.9, 10)
        result = k(coords, hull=poly, support=support, edge_correction="all")
        _, k_iso = k(coords, hull=poly, support=support, edge_correction="isotropic")
        np.testing.assert_allclose(result.isotropic, k_iso)

    def test_translate_matches_explicit_translate_call(self, coords_and_poly):
        coords, poly = coords_and_poly
        max_r, _ = max_radius(poly, points=coords, method="erosion_threshold")
        support = np.linspace(0, max_r * 0.9, 10)
        result = k(coords, hull=poly, support=support, edge_correction="all")
        _, k_tra = k(coords, hull=poly, support=support, edge_correction="translate")
        np.testing.assert_allclose(result.translate, k_tra)


class TestLDefault:
    """Tests for l() called with edge_correction='all'
    — the all-three-corrections mode.
    """

    @pytest.fixture
    def default_result(self, coords_and_poly):
        coords, poly = coords_and_poly
        max_r, _ = max_radius(poly, points=coords, method="erosion_threshold")
        support = np.linspace(0, max_r * 1.5, 20)
        return l(coords, hull=poly, support=support, edge_correction="all"), support

    def test_returns_lestresult(self, coords_and_poly):
        coords, poly = coords_and_poly
        result = l(coords, hull=poly, edge_correction="all")
        assert isinstance(result, LEstResult)

    def test_theo_equals_support(self, default_result):
        result, _ = default_result
        np.testing.assert_allclose(result.theo, result.support)

    def test_l_iso_is_sqrt_k_over_pi(self, coords_and_poly):
        coords, poly = coords_and_poly
        max_r, _ = max_radius(poly, points=coords, method="erosion_threshold")
        support = np.linspace(0, max_r * 0.9, 10)
        k_result = k(coords, hull=poly, support=support, edge_correction="all")
        l_result = l(coords, hull=poly, support=support, edge_correction="all")
        np.testing.assert_allclose(
            l_result.isotropic, np.sqrt(k_result.isotropic / np.pi)
        )

    def test_l_translate_is_sqrt_k_over_pi(self, coords_and_poly):
        coords, poly = coords_and_poly
        max_r, _ = max_radius(poly, points=coords, method="erosion_threshold")
        support = np.linspace(0, max_r * 0.9, 10)
        k_result = k(coords, hull=poly, support=support, edge_correction="all")
        l_result = l(coords, hull=poly, support=support, edge_correction="all")
        np.testing.assert_allclose(
            l_result.translate, np.sqrt(k_result.translate / np.pi)
        )

    def test_linearized_theo_is_zero(self, coords_and_poly):
        coords, poly = coords_and_poly
        result = l(coords, hull=poly, linearized=True, edge_correction="all")
        assert isinstance(result, LEstResult)
        np.testing.assert_allclose(result.theo, 0.0)

    def test_border_nan_beyond_erosion_threshold(self, coords_and_poly):
        coords, poly = coords_and_poly
        max_r, _ = max_radius(poly, points=coords, method="erosion_threshold")
        support = np.linspace(0, max_r * 1.5, 20)
        result = l(coords, hull=poly, support=support, edge_correction="all")
        beyond = support > max_r
        assert np.all(np.isnan(result.border[beyond]))


# ---------------------------------------------------------------------------
# Simulation-based tests: f_test, g_test, j_test, k_test, l_test (gh-218)
# ---------------------------------------------------------------------------

from pointpats import f_test, g_test, j_test, k_test, l_test  # noqa: E402
from pointpats.distance_statistics import (  # noqa: E402
    FtestResult,
    GtestResult,
    JtestResult,
    KtestResult,
    LtestResult,
    _truncate,
)

_N_SIMS = 9

_TEST_CASES = (
    [(f_test, FtestResult, ec) for ec in (None, "raw", "rs", "km", "cs")]
    + [
        (g_test, GtestResult, ec)
        for ec in (None, "raw", "rs", "erosion", "km", "hanisch")
    ]
    + [(j_test, JtestResult, ec) for ec in (None, "un", "rs", "km", "han")]
    + [
        (k_test, KtestResult, ec)
        for ec in (None, "border", "isotropic", "translate", "erosion")
    ]
    + [
        (l_test, LtestResult, ec)
        for ec in (None, "border", "isotropic", "translate", "erosion")
    ]
)


@pytest.fixture
def csr_unit_square():
    bbox = np.array([0.0, 0.0, 1.0, 1.0])
    return poisson(bbox, size=100, rng=218), bbox


@pytest.mark.parametrize(
    "test_func,result_type,edge_correction",
    _TEST_CASES,
    ids=[f"{fn.__name__}-{ec}" for fn, _, ec in _TEST_CASES],
)
@pytest.mark.filterwarnings("ignore:requested .* bins to evaluate the J function")
def test_ripley_test_runs_and_shapes(
    csr_unit_square, test_func, result_type, edge_correction
):
    coords, bbox = csr_unit_square
    result = test_func(
        coords,
        hull=bbox,
        edge_correction=edge_correction,
        keep_simulations=True,
        n_simulations=_N_SIMS,
        n_jobs=1,
    )
    assert isinstance(result, result_type)
    n_support = len(result.support)
    assert n_support > 0
    assert result.statistic.shape == (n_support,)
    assert result.pvalue.shape == (n_support,)
    assert result.simulations.shape == (_N_SIMS, n_support)
    finite = np.isfinite(result.pvalue)
    assert finite.any()
    assert ((result.pvalue[finite] > 0) & (result.pvalue[finite] <= 1)).all()


@pytest.mark.parametrize(
    "test_func", [f_test, g_test, j_test, k_test, l_test], ids=lambda f: f.__name__
)
def test_ripley_test_without_kept_simulations(csr_unit_square, test_func):
    coords, bbox = csr_unit_square
    result = test_func(
        coords, hull=bbox, n_simulations=_N_SIMS, n_jobs=1, edge_correction=None
    )
    assert result is not None
    assert result.simulations is None


@pytest.mark.parametrize(
    "test_func", [f_test, g_test, j_test, k_test, l_test], ids=lambda f: f.__name__
)
def test_ripley_test_rejects_all(csr_unit_square, test_func):
    coords, bbox = csr_unit_square
    with pytest.raises(ValueError, match="edge_correction='all'"):
        test_func(
            coords, hull=bbox, edge_correction="all", n_simulations=_N_SIMS, n_jobs=1
        )


@pytest.mark.parametrize(
    "test_func,stat_func,edge_correction",
    [
        (g_test, g, "rs"),
        (g_test, g, "km"),
        (g_test, g, "hanisch"),
        (k_test, k, None),
        (k_test, k, "isotropic"),
        (k_test, k, "erosion"),
        (l_test, l, "translate"),
    ],
)
def test_ripley_test_observed_uses_hull(test_func, stat_func, edge_correction):
    # Points occupy only the lower-left corner of a much larger window, so a
    # statistic computed on the points' own convex hull differs markedly from
    # one computed on the supplied window.
    coords = poisson(np.array([0.0, 0.0, 0.5, 0.5]), size=60, rng=7)
    window = box(0, 0, 1, 1)
    result = test_func(
        coords,
        hull=window,
        edge_correction=edge_correction,
        n_simulations=_N_SIMS,
        n_jobs=1,
    )
    expected_support, expected = stat_func(
        coords, support=result.support, hull=window, edge_correction=edge_correction
    )
    np.testing.assert_allclose(result.support, expected_support)
    np.testing.assert_allclose(result.statistic, expected)


def test_j_test_truncation_shapes(csr_unit_square):
    coords, bbox = csr_unit_square
    n_bins = 40
    # The support reaches well past the largest empty-space distance, so F hits
    # 1 and J becomes infinite, forcing truncation.
    with pytest.warns(UserWarning, match="bins to evaluate the J function"):
        result = j_test(
            coords,
            support=(0.0, 0.5, n_bins),
            hull=bbox,
            edge_correction=None,
            keep_simulations=True,
            n_simulations=_N_SIMS,
            n_jobs=1,
        )
    n_support = len(result.support)
    assert n_support < n_bins
    assert result.statistic.shape == (n_support,)
    assert result.pvalue.shape == (n_support,)
    assert result.simulations.shape == (_N_SIMS, n_support)
    assert np.isfinite(result.statistic).all()


def test_truncate_slices_simulations_along_support_axis():
    support = np.arange(5.0)
    stat = np.array([1.0, 2.0, 3.0, np.inf, 5.0])
    pvalue = np.arange(5.0)
    sims = np.arange(15.0).reshape(3, 5)
    s, st, p, sm = _truncate(support, stat, pvalue, sims)
    np.testing.assert_array_equal(s, support[:3])
    np.testing.assert_array_equal(st, stat[:3])
    np.testing.assert_array_equal(p, pvalue[:3])
    np.testing.assert_array_equal(sm, sims[:, :3])


def test_pvalue_nan_where_observed_statistic_not_finite(monkeypatch):
    # A stub statistic that is NaN/inf in some bins for the observed pattern
    # only; simulations are finite everywhere. A non-finite observed value
    # must not yield a (spuriously significant) p-value.
    from pointpats import distance_statistics as ds

    observed = poisson(np.array([0.0, 0.0, 1.0, 1.0]), size=30, rng=1)
    support = np.linspace(0, 0.2, 5)

    def stub(coordinates, support=None, distances=None, **kwargs):  # noqa: ARG001
        values = np.full(5, 0.5)
        if coordinates is observed:
            values[2] = np.nan
            values[4] = np.inf
        return np.linspace(0, 0.2, 5), values

    monkeypatch.setitem(ds._ripley_dispatch, "K", (stub, ds.KtestResult))
    result = ds.k_test(
        observed,
        support=support,
        hull=np.array([0.0, 0.0, 1.0, 1.0]),
        edge_correction=None,
        n_simulations=_N_SIMS,
        n_jobs=1,
    )
    np.testing.assert_array_equal(
        np.isnan(result.pvalue), [False, False, True, False, True]
    )
    np.testing.assert_allclose(result.pvalue[[0, 1, 3]], 1.0)


def test_pvalue_counts_simulations_in_each_tail(monkeypatch):
    # Observed above every simulation, below every one, tied with all, and a
    # bin where every simulation is NaN.
    from pointpats import distance_statistics as ds

    observed = poisson(np.array([0.0, 0.0, 1.0, 1.0]), size=30, rng=2)
    support = np.linspace(0, 0.3, 4)

    def stub(coordinates, support=None, distances=None, **kwargs):  # noqa: ARG001
        if coordinates is observed:
            return np.linspace(0, 0.3, 4), np.array([2.0, 0.0, 1.0, 1.0])
        return np.linspace(0, 0.3, 4), np.array([1.0, 1.0, 1.0, np.nan])

    monkeypatch.setitem(ds._ripley_dispatch, "K", (stub, ds.KtestResult))
    result = ds.k_test(
        observed,
        support=support,
        hull=np.array([0.0, 0.0, 1.0, 1.0]),
        edge_correction=None,
        n_simulations=_N_SIMS,
        n_jobs=1,
    )
    expected = [1 / (_N_SIMS + 1), 1 / (_N_SIMS + 1), 1.0, np.nan]
    np.testing.assert_allclose(result.pvalue, expected)


@pytest.mark.parametrize("test_func", [g_test, k_test], ids=lambda f: f.__name__)
def test_ripley_test_detects_clustering(test_func):
    # A strongly clustered pattern lies above every CSR simulation at short
    # distances, so the smallest attainable p-value is reached there.
    bbox = np.array([0.0, 0.0, 1.0, 1.0])
    coords = cluster_poisson(bbox, size=100, n_seeds=3, cluster_radius=0.05, rng=218)
    n_sims = 39
    result = test_func(
        coords,
        hull=bbox,
        support=np.linspace(0.01, 0.1, 10),
        edge_correction=None,
        keep_simulations=True,
        n_simulations=n_sims,
        n_jobs=1,
    )
    above_all = (result.statistic > result.simulations).all(axis=0)
    assert above_all.any()
    np.testing.assert_allclose(result.pvalue[above_all], 1 / (n_sims + 1))


def test_j_test_warning_when_first_value_is_infinite(monkeypatch):
    from pointpats import distance_statistics as ds

    support = np.linspace(0.1, 1.0, 5)

    def fake_ripley_test(*_args, **_kwargs):
        stat = np.array([np.inf, 1.0, 1.0, 1.0, 1.0])
        return ds.JtestResult(support, stat, np.full(5, 0.5), None)

    monkeypatch.setattr(ds, "_ripley_test", fake_ripley_test)
    coords = np.random.default_rng(8).uniform(0, 1, (20, 2))
    with pytest.warns(UserWarning, match="bins to evaluate the J function"):
        res = ds.j_test(coords, support=support, n_simulations=3, truncate=True)
    assert len(res.support) == 0


def test_simulation_alignment_with_unsorted_support():
    """Clipped simulation values land in the bins of the support they keep."""
    from pointpats import distance_statistics as ds

    support = np.array([0.5, 0.1, 0.3, 0.2])

    def clipping_stat(coords, support=None, **kwargs):  # noqa: ARG001
        kept = support[support <= 0.35]
        return kept, kept * 10

    sim = ds._run_one_ripley_simulation(
        "K",
        20,
        np.array([0.0, 0.0, 1.0, 1.0]),
        clipping_stat,
        "euclidean",
        None,
        {"support": support},
        support,
    )
    np.testing.assert_allclose(sim, [np.nan, 1.0, 3.0, 2.0])


def test_ripley_test_zero_simulations_warns_and_returns_nan():
    coords = np.random.default_rng(8).uniform(0, 10, (30, 2))
    with pytest.warns(UserWarning, match="n_simulations must be positive"):
        res = g_test(coords, hull=box(0, 0, 10, 10), n_simulations=0, n_jobs=1)
    assert np.isnan(res.pvalue).all()


# ---------------------------------------------------------------------------
# Kaplan-Meier: tie convention (d == b is observed) and vectorized estimator
# ---------------------------------------------------------------------------

from pointpats.distance_statistics import _kaplan_meier_cdf  # noqa: E402


def _km_cdf_reference(obs_times, events):
    """Straightforward product-limit loop, kept as an oracle."""
    obs_times = np.asarray(obs_times, dtype=float)
    events = np.asarray(events, dtype=int)
    unique_t = np.unique(obs_times[events == 1])
    survival, cdf = 1.0, []
    for t in unique_t:
        n_at_risk = (obs_times >= t).sum()
        n_events = ((obs_times == t) & (events == 1)).sum()
        survival *= 1.0 - n_events / n_at_risk
        cdf.append(1.0 - survival)
    return unique_t, np.array(cdf)


class TestKaplanMeier:
    def test_textbook_example(self):
        # t=1: 5 at risk, 1 event -> S=.8; t=2: 4 at risk, 1 event (+1 censored)
        # -> S=.6; t=3: 2 at risk, 1 event -> S=.3; t=4 censored.
        t, cdf = _kaplan_meier_cdf([1, 2, 2, 3, 4], [1, 1, 0, 1, 0])
        np.testing.assert_allclose(t, [1, 2, 3])
        np.testing.assert_allclose(cdf, [0.2, 0.4, 0.7])

    def test_all_censored_is_empty(self):
        t, cdf = _kaplan_meier_cdf([1.0, 2.0], [0, 0])
        assert t.size == 0 and cdf.size == 0

    @pytest.mark.parametrize("seed", range(5))
    def test_matches_reference_with_ties_and_censoring(self, seed):
        r = np.random.default_rng(seed)
        obs = r.integers(0, 30, 400).astype(float) / 4  # many ties
        ev = r.integers(0, 2, 400)
        t, cdf = _kaplan_meier_cdf(obs, ev)
        t_ref, cdf_ref = _km_cdf_reference(obs, ev)
        np.testing.assert_array_equal(t, t_ref)
        np.testing.assert_allclose(cdf, cdf_ref, rtol=1e-12, atol=0)

    def test_tie_with_boundary_counts_as_observed(self):
        # Baddeley & Gill / spatstat: a distance equal to the boundary
        # distance is observed (d <= b), not censored.
        from pointpats.distance_statistics import _km_estimate

        dists = np.array([1.0, 2.0, 3.0])
        dtb = np.array([1.0, 1.5, 5.0])
        # obs = [1, 1.5, 3]; events = [1, 0, 1]
        # t=1: 3 at risk, 1 event -> S=2/3; t=3: 1 at risk, 1 event -> S=0
        np.testing.assert_allclose(
            _km_estimate(dists, dtb, np.array([0.0, 1.0, 2.0, 3.0])),
            [0.0, 1 / 3, 1 / 3, 1.0],
        )

    @pytest.mark.parametrize("edge_correction", ["km", "all"])
    def test_g_km_ties_with_boundary(self, edge_correction):
        # nnd = [1, 1, 4] and distance to boundary = [1, 1, 5] exactly, so the
        # first two points tie with the boundary and must count as observed.
        coords = np.array([[1.0, 5.0], [1.0, 6.0], [5.0, 5.0]])
        support = np.array([0.0, 1.0, 2.0, 4.0])
        res = g(
            coords,
            support=support,
            hull=box(0, 0, 10, 10),
            edge_correction=edge_correction,
        )
        values = res.km if edge_correction == "all" else res[1]
        np.testing.assert_allclose(values, [0.0, 2 / 3, 2 / 3, 1.0])


# ---------------------------------------------------------------------------
# Agreement with spatstat (reference values in data/spatstat_reference.json,
# generated by data/make_spatstat_reference.R)
# ---------------------------------------------------------------------------

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import pointpats.distance_statistics as _ds  # noqa: E402

_SPATSTAT = json.loads(
    (Path(__file__).parent / "data" / "spatstat_reference.json").read_text()
)
_R = np.array(_SPATSTAT["r"])


def _spatstat_case(name):
    c = _SPATSTAT["cases"][name]
    coords = np.column_stack([c["x"], c["y"]])
    window = shapely.Polygon(zip(c["window_x"], c["window_y"], strict=True))
    # spatstat writes undefined values (e.g. J beyond where F reaches 1) as "NA".
    ref = {
        key: np.array([np.nan if x == "NA" else x for x in np.atleast_1d(v)], float)
        for key, v in c.items()
    }
    return coords, window, ref


@pytest.fixture
def spatstat_pixels(monkeypatch):
    """Make f()/j() use spatstat's Fest pixel centres as their test points,
    so F is computed on exactly the same locations as the reference."""
    _, _, ref = _spatstat_case("rectangle")
    xx, yy = np.meshgrid(ref["pixel_xcol"], ref["pixel_yrow"])
    pixels = np.column_stack([xx.ravel(), yy.ravel()])
    monkeypatch.setattr(
        _ds,
        "poisson",
        lambda hull, size=None, rng=None, **kw: pixels[:, None, :],  # noqa: ARG005
    )
    return pixels


@pytest.mark.parametrize("window", ["rectangle", "lshape"])
@pytest.mark.parametrize(
    "field,key",
    [("raw", "G_raw"), ("rs", "G_rs"), ("km", "G_km"), ("hanisch", "G_han")],
)
def test_g_matches_spatstat(window, field, key):
    coords, poly, ref = _spatstat_case(window)
    gall = g(coords, support=_R, hull=poly, edge_correction="all")
    ours = getattr(gall, field)
    # pointpats' rs is NaN beyond the erosion threshold; compare where defined.
    defined = np.isfinite(ours)
    assert defined.sum() >= 5
    # spatstat's Hanisch estimate bins distances on its r grid and divides each
    # bin by the eroded area at the bin edge; pointpats uses each distance's
    # exact eroded area (the continuous form), hence 1e-5 for the rectangle.
    # For polygonal windows spatstat's eroded.areas() rasterises the window
    # (as.mask), overestimating the L-shape's eroded area by ~1% (39.17 vs an
    # exact 38.84 at d = 0.1), so that case is only a loose consistency check.
    atol = 1e-10
    if field == "hanisch":
        atol = 2e-3 if window == "lshape" else 1e-5
    np.testing.assert_allclose(ours[defined], ref[key][defined], atol=atol)


@pytest.mark.usefixtures("spatstat_pixels")
@pytest.mark.parametrize(
    "field,key",
    [("raw", "F_raw"), ("rs", "F_rs"), ("km", "F_km"), ("cs", "F_cs")],
)
def test_f_matches_spatstat_on_its_pixels(field, key):
    coords, poly, ref = _spatstat_case("rectangle")
    fall = f(coords, support=_R, hull=poly, edge_correction="all")
    # spatstat's cs bins distances on its r grid (width 1e-4) and divides each
    # bin by the eroded area at the bin edge; pointpats uses each distance's
    # exact eroded area, the continuous form of the same estimator. spatstat's
    # Kaplan-Meier also bins observations on that grid; with ~245k pixels many
    # share a bin, so its KM is approximate at the 1e-5 level.
    atol = {"cs": 1e-5, "km": 5e-5}.get(field, 1e-10)
    np.testing.assert_allclose(getattr(fall, field), ref[key], atol=atol)


@pytest.mark.usefixtures("spatstat_pixels")
@pytest.mark.parametrize(
    "edge_correction,key", [("rs", "J_rs"), ("km", "J_km"), ("han", "J_han")]
)
def test_j_matches_spatstat_on_its_pixels(edge_correction, key):
    coords, poly, ref = _spatstat_case("rectangle")
    support, jvals = j(
        coords, support=_R, hull=poly, edge_correction=edge_correction, truncate=False
    )
    expected = ref[key]
    finite = np.isfinite(jvals) & np.isfinite(expected)
    assert finite.sum() >= 5
    # J inherits the binning differences of F km and F cs (see the F test).
    atol = {"km": 1e-4, "han": 1e-4}.get(edge_correction, 1e-10)
    np.testing.assert_allclose(jvals[finite], expected[finite], rtol=1e-8, atol=atol)


def test_uncorrected_g_normalises_by_all_points():
    # A support that stops short of the largest nearest-neighbour distance
    # must not force G to 1 at its last value.
    coords, poly, ref = _spatstat_case("rectangle")
    short = _R[:6]  # up to r = 0.5 < max nnd
    assert short[-1] < ref["max_nnd"]
    _, gvals = g(coords, support=short, hull=poly, edge_correction=None)
    np.testing.assert_allclose(gvals, ref["G_raw"][:6], atol=1e-10)


@pytest.mark.usefixtures("spatstat_pixels")
def test_uncorrected_f_normalises_by_all_test_points():
    coords, poly, ref = _spatstat_case("rectangle")
    short = _R[:6]
    _, fvals = f(coords, support=short, hull=poly, edge_correction=None)
    assert ref["F_raw"][5] < 0.9
    np.testing.assert_allclose(fvals, ref["F_raw"][:6], atol=1e-10)


def test_j_rs_is_nan_where_g_rs_is_undefined():
    rng = np.random.default_rng(1)
    coords = rng.uniform(0, 10, (15, 2))
    poly = box(0, 0, 10, 10)
    support = np.linspace(0, 6, 13)
    g_support, _ = g(coords, hull=poly, support=support, edge_correction="rs")
    s, jv = j(
        coords,
        hull=poly,
        support=support,
        edge_correction="rs",
        truncate=False,
        rng=0,
    )
    beyond = s > g_support.max()
    assert beyond.any()
    assert np.isnan(jv[beyond]).all()
    assert not (jv == 0).any()


# ---------------------------------------------------------------------------
# _translate_pair_weights: zero-overlap fallback and support-distance filter
# ---------------------------------------------------------------------------

from pointpats.distance_statistics import _translate_pair_weights  # noqa: E402


def _corner_pattern(scale):
    """Random points plus two opposite corners, whose translated windows meet
    in a single point (zero-area overlap)."""
    inner = np.random.default_rng(3).uniform(0.1, 0.9, (25, 2))
    coords = np.vstack([inner, [[0.0, 0.0], [1.0, 1.0]]]) * scale
    return coords, box(0, 0, scale, scale)


class TestTranslatePairWeights:
    def test_zero_overlap_fallback_is_window_area(self):
        scale = 1000.0
        coords = np.array([[0.0, 0.0], [scale, scale]])
        poly = box(0, 0, scale, scale)
        weights = _translate_pair_weights(coords, poly, poly.area)
        # A zero-area overlap falls back to "no correction" (e_ij = 1), i.e.
        # weight = area, not area**2 (which depends on the units).
        np.testing.assert_allclose(weights, [poly.area])

    def test_k_translate_is_scale_equivariant(self):
        # K has units of area: scaling coordinates by c scales K(c r) by c**2.
        # The corner pair (zero overlap) lies within the support.
        c = 1000.0
        coords1, poly1 = _corner_pattern(1.0)
        coordsc, polyc = _corner_pattern(c)
        support = np.linspace(0, 1.5, 7)
        _, k1 = k(coords1, hull=poly1, support=support, edge_correction="translate")
        _, kc = k(coordsc, hull=polyc, support=support * c, edge_correction="translate")
        np.testing.assert_allclose(kc, k1 * c**2, rtol=1e-9)

    def test_pair_mask_matches_full_weights(self, rng):
        coords = rng.uniform(0, 10, (40, 2))
        poly = box(0, 0, 10, 10)
        full = _translate_pair_weights(coords, poly, poly.area)
        mask = spatial.distance.pdist(coords) < 2.5
        assert 0 < mask.sum() < len(mask)
        masked = _translate_pair_weights(coords, poly, poly.area, pair_mask=mask)
        assert masked.shape == full.shape
        np.testing.assert_allclose(masked[mask], full[mask])
        assert np.isnan(masked[~mask]).all()

    def test_k_translate_only_builds_geometry_within_support(self, rng, monkeypatch):
        coords = rng.uniform(0, 10, (60, 2))
        poly = box(0, 0, 10, 10)
        support = np.linspace(0, 2, 5)
        n_close = int((spatial.distance.pdist(coords) < support.max()).sum())

        calls = []
        real_intersection = shapely.intersection

        def counting_intersection(a, b, *args, **kwargs):
            calls.append(np.size(b))
            return real_intersection(a, b, *args, **kwargs)

        monkeypatch.setattr(shapely, "intersection", counting_intersection)
        k(coords, hull=poly, support=support, edge_correction="translate")
        assert calls == [n_close]

    def test_k_translate_unchanged_by_filter(self, rng):
        coords = rng.uniform(0, 10, (60, 2))
        poly = box(0, 0, 10, 10)
        support = np.linspace(0, 3, 7)
        n = len(coords)
        d = spatial.distance.pdist(coords)
        w = _translate_pair_weights(coords, poly, poly.area)
        scale = 2.0 / (n * (n - 1))
        expected = np.array([scale * w[d < r].sum() for r in support])
        _, kvals = k(coords, hull=poly, support=support, edge_correction="translate")
        np.testing.assert_allclose(kvals, expected, rtol=1e-12)


@pytest.mark.parametrize("edge_correction", [None, "isotropic"])
def test_k_scales_by_n_times_n_minus_one(edge_correction):
    # K(r) = |W| / (n (n - 1)) * sum over ordered pairs with d_ij < r of the
    # pair weights, as in spatstat. Far from the boundary every isotropic weight
    # is 1, so both reduce to the plain pair count. (Translate weights exceed 1
    # for any shift; see TestTranslatePairWeights.)
    rng = np.random.default_rng(10)
    coords = rng.uniform(40, 60, (30, 2))
    poly = box(0, 0, 100, 100)
    support = np.linspace(0, 5, 6)
    _, values = k(coords, support=support, hull=poly, edge_correction=edge_correction)
    d = spatial.distance.pdist(coords)
    n = len(coords)
    expected = [2 * (d < r).sum() * poly.area / (n * (n - 1)) for r in support]
    np.testing.assert_allclose(values, expected, rtol=1e-6)


@pytest.mark.parametrize("window", ["rectangle", "lshape"])
@pytest.mark.parametrize(
    "edge_correction,key",
    [
        (None, "K_none"),
        ("border", "K_border"),
        ("isotropic", "K_iso"),
        # Kest's translate weights for polygonal windows use a pixelised set
        # covariance (~0.2% off); the reference uses exact polygon overlaps.
        ("translate", "K_trans_exact"),
    ],
)
def test_k_matches_spatstat(window, edge_correction, key):
    coords, poly, ref = _spatstat_case(window)
    support, kvals = k(coords, support=_R, hull=poly, edge_correction=edge_correction)
    # "border" clips the support at the erosion threshold; compare what remains.
    np.testing.assert_allclose(support, _R[: len(support)])
    np.testing.assert_allclose(kvals, ref[key][: len(kvals)], rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("window", ["rectangle", "lshape"])
def test_l_isotropic_matches_spatstat(window):
    coords, poly, ref = _spatstat_case(window)
    _, lvals = l(coords, support=_R, hull=poly, edge_correction="isotropic")
    np.testing.assert_allclose(lvals, np.sqrt(ref["K_iso"] / np.pi), rtol=1e-8)


class TestCircleFractionInside:
    """Exact arc fractions used by Ripley's isotropic correction."""

    def _frac(self, centres, radii, poly):
        from pointpats.distance_statistics import _circle_fraction_inside

        return _circle_fraction_inside(np.asarray(centres, float), radii, poly)

    def test_simple_cases_in_unit_square(self):
        sq = box(0, 0, 1, 1)
        frac = self._frac(
            [[0.5, 0.5], [0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [3.0, 3.0]],
            np.array([0.2, 0.5, 0.3, 0.5, 0.1]),
            sq,
        )
        # inside; quarter at a corner; half on an edge; tangent to all four
        # edges (touching, so fully inside); entirely outside.
        np.testing.assert_allclose(frac, [1.0, 0.25, 0.5, 1.0, 0.0], atol=1e-12)

    def test_crossing_one_edge_matches_closed_form(self):
        # Circle centred at distance h < r from a single edge: the outside arc
        # subtends 2*arccos(h / r).
        h, r = 0.3, 0.5
        frac = self._frac([[5.0, h]], np.array([r]), box(0, 0, 10, 10))
        np.testing.assert_allclose(frac, 1 - np.arccos(h / r) / np.pi, atol=1e-12)

    def test_hole_is_outside(self):
        holed = shapely.Polygon(
            box(0, 0, 10, 10).exterior.coords, [box(4, 4, 6, 6).exterior.coords]
        )
        # Centre on the hole's left edge: the circle is half inside the hole.
        frac = self._frac([[4.0, 5.0]], np.array([0.5]), holed)
        np.testing.assert_allclose(frac, [0.5], atol=1e-12)
        # A circle surrounding the hole without touching it is fully inside.
        frac = self._frac([[5.0, 5.0]], np.array([2.0]), holed)
        np.testing.assert_allclose(frac, [1.0], atol=1e-12)


class TestIsotropicScaling:
    """Memory-bounded circle fractions and Euclidean-only isotropic K."""

    @staticmethod
    def _many_sided_window(n_edges):
        theta = np.linspace(0, 2 * np.pi, n_edges, endpoint=False)
        return shapely.Polygon(np.column_stack([np.cos(theta), np.sin(theta)]) * 10)

    @staticmethod
    def _boundary_circles(n, rng):
        # Centres near the rim so every circle crosses the boundary.
        ang = rng.uniform(0, 2 * np.pi, n)
        rad = rng.uniform(9.0, 9.9, n)
        centres = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
        return centres, rng.uniform(0.5, 2.0, n)

    def test_peak_memory_is_bounded_for_detailed_windows(self):
        import tracemalloc

        from pointpats.distance_statistics import _circle_fraction_inside

        poly = self._many_sided_window(2048)
        centres, radii = self._boundary_circles(1000, np.random.default_rng(0))
        tracemalloc.start()
        _circle_fraction_inside(centres, radii, poly)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        # Unchunked, each (P, E) intermediate is 1000 * 2048 * 8 B = 16 MB and
        # several are alive at once.
        assert peak < 40e6, f"peak {peak / 1e6:.0f} MB"

    @pytest.mark.parametrize("budget", [1, 37, 5000])
    def test_chunked_fractions_identical(self, monkeypatch, budget):
        from pointpats import distance_statistics as ds

        poly = self._many_sided_window(64)
        centres, radii = self._boundary_circles(300, np.random.default_rng(1))
        expected = ds._circle_fraction_inside(centres, radii, poly)
        monkeypatch.setattr(ds, "_CIRCLE_CHUNK_ELEMENTS", budget)
        np.testing.assert_array_equal(
            ds._circle_fraction_inside(centres, radii, poly), expected
        )

    @pytest.mark.parametrize("metric", ["cityblock", "chebyshev"])
    def test_isotropic_rejects_non_euclidean_metric(self, metric):
        coords = np.random.default_rng(2).uniform(0, 10, (40, 2))
        with pytest.raises(ValueError, match="Euclidean"):
            k(
                coords,
                hull=box(0, 0, 10, 10),
                metric=metric,
                edge_correction="isotropic",
            )

    def test_isotropic_accepts_precomputed_distances(self):
        coords = np.random.default_rng(3).uniform(0, 10, (40, 2))
        poly = box(0, 0, 10, 10)
        support = np.linspace(0, 3, 7)
        _, direct = k(coords, support=support, hull=poly, edge_correction="isotropic")
        _, pre = k(
            coords,
            support=support,
            hull=poly,
            distances=spatial.distance.pdist(coords),
            metric="precomputed",
            edge_correction="isotropic",
        )
        np.testing.assert_allclose(pre, direct, rtol=1e-12)


class TestCircleFractionEdgePruning:
    """Only edges near a circle are examined, so detailed windows stay fast."""

    @staticmethod
    def _detailed_holed_window(n_edges):
        theta = np.linspace(0, 2 * np.pi, n_edges, endpoint=False)
        # A wobbly outer ring (not convex) with two square holes.
        rho = 10 + 0.3 * np.sin(7 * theta)
        outer = np.column_stack([rho * np.cos(theta), rho * np.sin(theta)])
        holes = [box(-3, -3, -1, -1).exterior.coords, box(2, 1, 4, 3).exterior.coords]
        return shapely.Polygon(outer, holes)

    def test_matches_dense_polygon_reference(self):
        from pointpats.distance_statistics import _circle_fraction_inside

        poly = self._detailed_holed_window(512)
        rng = np.random.default_rng(4)
        centres = rng.uniform(-10, 10, (200, 2))
        radii = rng.uniform(0.2, 4.0, 200)
        frac = _circle_fraction_inside(centres, radii, poly)
        rings = shapely.buffer(shapely.points(centres), radii, quad_segs=2048)
        circles = shapely.get_exterior_ring(rings)
        expected = shapely.length(shapely.intersection(circles, poly)) / shapely.length(
            circles
        )
        np.testing.assert_allclose(frac, expected, atol=1e-5)

    def test_detailed_window_is_fast(self):
        import time

        from pointpats.distance_statistics import _circle_fraction_inside

        # Examining every edge for every circle took ~10 s here.
        poly = self._detailed_holed_window(4096)
        rng = np.random.default_rng(5)
        ang = rng.uniform(0, 2 * np.pi, 20_000)
        rad = rng.uniform(8.5, 9.5, 20_000)
        centres = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
        radii = rng.uniform(1.0, 2.5, 20_000)
        start = time.perf_counter()
        _circle_fraction_inside(centres, radii, poly)
        elapsed = time.perf_counter() - start
        assert elapsed < 3.0, f"{elapsed:.1f}s"


class TestIsotropicEdgeCases:
    """Circles through window vertices and non-Euclidean metrics."""

    def test_circles_through_window_vertices(self):
        # With a convex-hull window every hull vertex is a data point, so pair
        # circles pass exactly through vertices; such crossings must not be lost.
        from pointpats.distance_statistics import _circle_fraction_inside

        rng = np.random.default_rng(0)
        for _ in range(8):
            pts = rng.uniform(0, 1, (30, 2))
            hull = shapely.MultiPoint(pts).convex_hull
            verts = np.asarray(hull.exterior.coords)[:-1]
            for i in range(len(pts)):
                d = np.linalg.norm(verts - pts[i], axis=1)
                keep = d > 1e-9
                centres = np.repeat(pts[i : i + 1], keep.sum(), axis=0)
                frac = _circle_fraction_inside(centres, d[keep], hull)
                circles = shapely.get_exterior_ring(
                    shapely.buffer(shapely.points(centres), d[keep], quad_segs=4096)
                )
                expected = shapely.length(
                    shapely.intersection(circles, hull)
                ) / shapely.length(circles)
                # The reference polygonises the circle; this fine one is within
                # ~5e-6 (before the fix, errors reached 0.5).
                np.testing.assert_allclose(frac, expected, atol=2e-5)

    @pytest.mark.parametrize("func", [k, l])
    def test_all_with_non_euclidean_metric_keeps_other_corrections(self, func):
        coords = np.random.default_rng(6).uniform(0, 10, (50, 2))
        poly = box(0, 0, 10, 10)
        support = np.linspace(0, 2, 5)
        with pytest.warns(UserWarning, match="isotropic"):
            res = func(
                coords,
                support=support,
                hull=poly,
                metric="cityblock",
                edge_correction="all",
            )
        assert np.isnan(res.isotropic).all()
        for name in ("border", "translate"):
            _, single = func(
                coords,
                support=support,
                hull=poly,
                metric="cityblock",
                edge_correction=name,
            )
            np.testing.assert_allclose(getattr(res, name)[: len(single)], single)

    @pytest.mark.parametrize("alias", ["l2", "minkowski"])
    def test_isotropic_accepts_euclidean_aliases(self, alias):
        coords = np.random.default_rng(7).uniform(0, 10, (50, 2))
        poly = box(0, 0, 10, 10)
        support = np.linspace(0, 2, 5)
        _, expected = k(coords, support=support, hull=poly, edge_correction="isotropic")
        _, got = k(
            coords,
            support=support,
            hull=poly,
            metric=alias,
            edge_correction="isotropic",
        )
        np.testing.assert_allclose(got, expected)


class TestSharedTestPoints:
    """Corrected F/J reuse one set of empty-space test points (finding 6)."""

    @staticmethod
    def _data():
        coords = np.random.default_rng(9).uniform(0, 10, (60, 2))
        return coords, box(0, 0, 10, 10), np.linspace(0, 2, 9)

    @pytest.mark.parametrize("ec", [None, "rs", "km", "cs"])
    def test_f_test_points_match_seeded_draw(self, ec):
        from pointpats.random import poisson

        coords, poly, support = self._data()
        pts = poisson(poly, size=(1000, 1), rng=3).squeeze()
        _, seeded = f(coords, support=support, hull=poly, edge_correction=ec, rng=3)
        _, given = f(
            coords, support=support, hull=poly, edge_correction=ec, test_points=pts
        )
        np.testing.assert_allclose(given, seeded)

    def test_f_all_uses_test_points(self):
        from pointpats.random import poisson

        coords, poly, support = self._data()
        pts = poisson(poly, size=(1000, 1), rng=3).squeeze()
        seeded = f(coords, support=support, hull=poly, edge_correction="all", rng=3)
        given = f(
            coords, support=support, hull=poly, edge_correction="all", test_points=pts
        )
        for name in ("raw", "rs", "km", "cs"):
            np.testing.assert_allclose(getattr(given, name), getattr(seeded, name))

    @pytest.mark.parametrize("ec", ["rs", "km", "han", "all"])
    def test_j_test_points_match_seeded_draw(self, ec):
        from pointpats.random import poisson

        coords, poly, support = self._data()
        pts = poisson(poly, size=(1000, 1), rng=4).squeeze()
        kw = {
            "support": support,
            "hull": poly,
            "edge_correction": ec,
            "truncate": False,
        }
        seeded = j(coords, rng=4, **kw)
        given = j(coords, test_points=pts, **kw)
        np.testing.assert_allclose(np.asarray(given[1]), np.asarray(seeded[1]))
        if ec == "all":
            for name in ("rs", "km", "han", "un"):
                np.testing.assert_allclose(getattr(given, name), getattr(seeded, name))

    def test_supplied_distances_with_test_points(self):
        coords, poly, support = self._data()
        pts = np.random.default_rng(5).uniform(0, 10, (500, 2))
        d = spatial.cKDTree(coords).query(pts, k=1)[0]
        _, a = f(
            coords, support=support, hull=poly, edge_correction="km", test_points=pts
        )
        _, b = f(
            coords,
            support=support,
            hull=poly,
            edge_correction="km",
            test_points=pts,
            distances=d,
        )
        np.testing.assert_allclose(a, b)
        with pytest.raises(ValueError, match="test_points"):
            f(
                coords,
                support=support,
                hull=poly,
                edge_correction="km",
                test_points=pts,
                distances=d[:-1],
            )

    @pytest.mark.parametrize("calltype,ec", [("F", "km"), ("F", "cs"), ("J", "km")])
    def test_ripley_test_shares_points(self, monkeypatch, calltype, ec):
        from pointpats import distance_statistics as ds

        stat, container = ds._ripley_dispatch[calltype]
        seen = []

        def spy(*args, **kwargs):
            seen.append(kwargs.get("test_points"))
            return stat(*args, **kwargs)

        monkeypatch.setitem(ds._ripley_dispatch, calltype, (spy, container))
        coords, poly, support = self._data()
        test = ds.f_test if calltype == "F" else ds.j_test
        kw = {"truncate": False} if calltype == "J" else {}
        test(
            coords,
            support=support,
            hull=poly,
            edge_correction=ec,
            n_simulations=4,
            n_jobs=1,
            **kw,
        )
        assert len(seen) == 5
        assert seen[0] is not None
        for pts in seen[1:]:
            np.testing.assert_array_equal(pts, seen[0])


def test_j_all_forwards_metric():
    coords = np.random.default_rng(9).uniform(0, 10, (60, 2))
    poly = box(0, 0, 10, 10)
    support = np.linspace(0, 1.5, 6)
    test_points = np.random.default_rng(10).uniform(0, 10, (500, 2))
    kw = {"support": support, "hull": poly, "test_points": test_points}
    res = j(coords, metric="cityblock", edge_correction="all", **kw)
    g_res = g(
        coords, metric="cityblock", support=support, hull=poly, edge_correction="all"
    )
    f_res = f(coords, metric="cityblock", edge_correction="all", **kw)
    with np.errstate(invalid="ignore", divide="ignore"):
        expected = (1 - g_res.km) / (1 - f_res.km)
    np.testing.assert_allclose(res.km, expected)


def test_k_border_tree_and_precomputed_agree_on_ties():
    # Unit lattice: many pairwise distances equal the support values exactly.
    xs, ys = np.meshgrid(np.arange(1, 10), np.arange(1, 10))
    coords = np.column_stack([xs.ravel(), ys.ravel()]).astype(float)
    poly = box(0, 0, 10, 10)
    support = np.array([0.0, 1.0, 1.5, 2.0])
    _, k_tree = k(coords, support=support, hull=poly, edge_correction="border")
    _, k_pre = k(
        coords,
        support=support,
        distances=spatial.distance.pdist(coords),
        hull=poly,
        edge_correction="border",
    )
    np.testing.assert_allclose(k_tree, k_pre)
    # Strict d < r: at r = 1 no lattice neighbour (all at distance >= 1) counts.
    assert k_tree[0] == 0 and k_tree[1] == 0
