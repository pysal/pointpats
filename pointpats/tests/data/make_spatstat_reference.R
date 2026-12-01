# Generate spatstat reference values for pointpats' edge-corrected estimators.
#
# Run from the repository root (requires R with spatstat and jsonlite):
#   Rscript pointpats/tests/data/make_spatstat_reference.R
# Writes pointpats/tests/data/spatstat_reference.json.
suppressMessages({
  library(spatstat)
  library(jsonlite)
})

set.seed(218)
r <- seq(0, 2, by = 0.1)       # evaluation radii used by the tests
eps <- 1 / 64                  # pixel size for Fest (F uses a pixel raster)

# spatstat's border/rs/km estimators bin distances on the r grid (and Gest/Fest
# require finely spaced r), so every estimator is evaluated on a fine grid,
# fine enough that no distance shares a bin with an evaluation radius, and
# reported at r.
fine <- seq(0, 3, by = 0.0001)
at_r <- function(v) v[match(round(r, 6), round(fine, 6))]

windows <- list(
  rectangle = owin(c(0, 10), c(0, 6)),
  lshape = owin(poly = list(x = c(0, 10, 10, 4, 4, 0), y = c(0, 0, 3, 3, 6, 6)))
)


cases <- list()
for (name in names(windows)) {
  W <- windows[[name]]
  X <- runifpoint(80, win = W)
  # Kest's general (non-rectangle) path bins boundary distances on the r grid
  # for "border", so K is also evaluated on the fine grid.
  K <- Kest(X, r = fine, correction = c("none", "border", "isotropic", "translate"))
  # For polygonal windows Kest's translate weights come from a pixelised set
  # covariance (setcov); also compute them exactly with polygon overlaps.
  n <- npoints(X)
  A <- area(W)
  cp <- closepairs(X, max(r), what = "all")
  w_tr <- mapply(function(dx, dy) A / overlap.owin(W, shift(W, c(dx, dy))), cp$dx, cp$dy)
  K_trans_exact <- sapply(r, function(rr) sum(w_tr[cp$d < rr]) * A / (n * (n - 1)))
  G <- Gest(X, r = fine, correction = c("rs", "km", "han"))
  Graw <- Gest(X, r = fine, correction = "none")
  case <- list(
    x = X$x, y = X$y,
    window_x = vertices(W)$x, window_y = vertices(W)$y,
    K_none = at_r(K$un), K_border = at_r(K$border), K_iso = at_r(K$iso),
    K_trans = at_r(K$trans), K_trans_exact = K_trans_exact,
    G_raw = at_r(Graw$raw), G_rs = at_r(G$rs), G_km = at_r(G$km), G_han = at_r(G$han),
    max_nnd = max(nndist(X))
  )
  if (name == "rectangle") {
    # Fest evaluates F at every pixel centre, but its exactdt() snaps the data
    # points to the pixel grid, so its distances are approximate. To get exact
    # reference values we run Fest's own estimators (the same code, copied
    # from spatstat.explore::Fest) on exact pixel-centre distances. The copy is
    # first validated against Fest() itself on Fest's own distances.
    m <- as.mask(W, eps = eps)
    breaks <- handle.r.b.args(fine, NULL, W, eps)
    fest_estimators <- function(dist, bdry) {
      d <- dist <= bdry
      o <- pmin.int(dist, bdry)
      raw <- cumsum(hist(dist[dist <= max(fine)], breaks = breaks$val, plot = FALSE)$counts) / length(dist)
      x <- dist[d]
      a <- eroded.areas(W, fine)
      H <- cumsum(hist(x[x <= max(fine)], breaks = breaks$val, plot = FALSE)$counts / a)
      rk <- spatstat.univar::km.rs.opt(o, bdry, d, breaks, KM = TRUE, RS = TRUE)
      list(raw = raw, rs = rk$rs, km = rk$km, cs = H / max(H[is.finite(H)]))
    }
    e <- exactdt(X, eps = eps)
    b_pix <- bdist.pixels(e$d |> im(xcol = m$xcol, yrow = m$yrow) |> Window(), style = "matrix")
    own <- fest_estimators(as.vector(e$d), as.vector(b_pix))
    Fs <- Fest(X, r = fine, eps = eps, correction = c("rs", "km", "cs"))
    Fn <- Fest(X, r = fine, eps = eps, correction = "none")
    stopifnot(
      isTRUE(all.equal(own$rs, Fs$rs)), isTRUE(all.equal(own$km, Fs$km)),
      isTRUE(all.equal(own$cs, Fs$cs)), isTRUE(all.equal(own$raw, Fn$raw))
    )
    P <- as.matrix(expand.grid(x = m$xcol, y = m$yrow))
    pix <- ppp(P[, 1], P[, 2], window = W)
    ex <- fest_estimators(nncross(pix, X)$dist, bdist.points(pix))
    Gk <- G
    J <- function(gv, fv) spatstat.utils::ratiotweak(1 - gv, 1 - fv)
    case <- c(case, list(
      F_raw = at_r(ex$raw), F_rs = at_r(ex$rs), F_km = at_r(ex$km), F_cs = at_r(ex$cs),
      J_rs = at_r(J(Gk$rs, ex$rs)), J_km = at_r(J(Gk$km, ex$km)),
      J_han = at_r(J(Gk$han, ex$cs)),
      pixel_xcol = m$xcol, pixel_yrow = m$yrow
    ))
  }
  cases[[name]] <- case
}

out <- list(
  generator = "pointpats/tests/data/make_spatstat_reference.R",
  spatstat_version = as.character(packageVersion("spatstat")),
  spatstat_explore_version = as.character(packageVersion("spatstat.explore")),
  r = r,
  cases = cases
)
write_json(out, "pointpats/tests/data/spatstat_reference.json", digits = NA, auto_unbox = TRUE)
