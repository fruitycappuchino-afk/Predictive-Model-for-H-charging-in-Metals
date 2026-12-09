"""
Cell / primary dendrite arm spacing by DIRECTED linear intercept.

Cellular solidification structure is ANISOTROPIC -- the cells are rod-like and
their walls run parallel. A randomly-oriented test line would cut them at a
random angle and overestimate the spacing by 1/cos(theta). So:

  1. tile the image
  2. in each tile find the cell-wall orientation from the STRUCTURE TENSOR
     (the dominant gradient direction is perpendicular to the walls)
  3. lay test lines along that gradient direction, i.e. PERPENDICULAR to the
     walls -- the shortest, correct traverse
  4. count wall crossings along each line
  5. spacing = traversed length / crossings

A 2-D FFT of each tile gives an independent estimate of the same quantity and
is used as a cross-check.
"""
import numpy as np
from skimage import feature, filters
from scipy import ndimage as ndi


def tile_orientation(tile):
    """Cell-wall normal direction (radians) and how anisotropic the tile is.

    High-pass first: the structure tensor otherwise locks onto the slow
    illumination gradient across the tile instead of the fine cell ridges.
    """
    tile = tile - ndi.gaussian_filter(tile, 6)
    Axx, Axy, Ayy = feature.structure_tensor(tile, sigma=1.2, order="rc")
    axx, axy, ayy = Axx.mean(), Axy.mean(), Ayy.mean()
    # principal direction of the structure tensor
    theta = 0.5 * np.arctan2(2 * axy, axx - ayy)
    l1 = 0.5 * (axx + ayy) + 0.5 * np.hypot(2 * axy, axx - ayy)
    l2 = 0.5 * (axx + ayy) - 0.5 * np.hypot(2 * axy, axx - ayy)
    coherence = (l1 - l2) / (l1 + l2 + 1e-12)      # 1 = perfectly aligned
    return theta, coherence


def count_crossings(profile, smooth=0.6, prominence_frac=0.02):
    """Count cell walls along a 1-D intensity traverse."""
    p = ndi.gaussian_filter1d(profile, smooth)
    # detrend: cell walls sit on a slowly varying background
    p = p - ndi.gaussian_filter1d(p, 8)
    rng = p.max() - p.min()
    if rng <= 0:
        return 0
    above = p > prominence_frac * rng
    return int((np.diff(above.astype(np.int8)) == 1).sum())


def sample_line(img, y0, x0, theta, length):
    """Bilinear sample along a line of given direction."""
    n = int(length)
    t = np.arange(n)
    ys = y0 + t * np.sin(theta)
    xs = x0 + t * np.cos(theta)
    ok = (ys >= 0) & (ys < img.shape[0] - 1) & (xs >= 0) & (xs < img.shape[1] - 1)
    return ndi.map_coordinates(img, [ys[ok], xs[ok]], order=1), ok.sum()


def fft_spacing(tile, nm_px):
    """Dominant periodicity of a tile, from the radial FFT peak."""
    t = tile - tile.mean()
    w = np.outer(np.hanning(t.shape[0]), np.hanning(t.shape[1]))
    F = np.abs(np.fft.fftshift(np.fft.fft2(t * w))) ** 2
    cy, cx = np.array(F.shape) // 2
    Y, X = np.indices(F.shape)
    r = np.hypot(Y - cy, X - cx).astype(int)
    prof = ndi.mean(F, r, index=np.arange(1, min(cy, cx)))
    k = np.arange(1, len(prof) + 1)
    lam = tile.shape[0] / k
    sel = (lam > 2.5) & (lam < tile.shape[0] / 2)
    if not sel.any():
        return np.nan
    return float(lam[sel][np.argmax(prof[sel])] * nm_px / 1000.0)


def measure(img, nm_px, tile=96, min_coherence=0.10, lines_per_tile=5):
    """Returns per-tile records and the pooled directed-intercept spacing."""
    H, W = img.shape
    recs, tot_len_px, tot_cross = [], 0.0, 0
    for y in range(0, H - tile + 1, tile):
        for x in range(0, W - tile + 1, tile):
            t = img[y:y + tile, x:x + tile]
            th, coh = tile_orientation(t)
            if coh < min_coherence:
                continue
            cross_t, len_t = 0, 0.0
            for f in np.linspace(0.2, 0.8, lines_per_tile):
                # start on the tile edge, traverse ALONG the wall normal
                y0 = y + int(f * tile) if abs(np.cos(th)) > abs(np.sin(th)) else y
                x0 = x if abs(np.cos(th)) > abs(np.sin(th)) else x + int(f * tile)
                prof, n = sample_line(img, y0, x0, th, tile * 1.2)
                if n < tile * 0.5:
                    continue
                cross_t += count_crossings(prof); len_t += n
            if cross_t >= 3:
                recs.append({"y": y, "x": x, "theta_deg": float(np.degrees(th) % 180),
                             "coherence": float(coh),
                             "spacing_um": len_t * nm_px / 1000.0 / cross_t,
                             "fft_um": fft_spacing(t, nm_px)})
                tot_len_px += len_t; tot_cross += cross_t
    pooled = (tot_len_px * nm_px / 1000.0 / tot_cross) if tot_cross else np.nan
    return recs, pooled, tot_cross, tot_len_px * nm_px / 1000.0


def best_traverse(img, y, x, tile, nm_px, n_dirs=18, lines=5):
    """Find the true perpendicular traverse WITHOUT trusting any tensor sign
    convention: the direction perpendicular to the cell walls is simply the one
    that crosses the MOST walls per unit length (equivalently, the direction of
    minimum apparent spacing). Scan directions and take that maximum.
    """
    best = None
    for th in np.linspace(0, np.pi, n_dirs, endpoint=False):
        cross, length = 0, 0.0
        for f in np.linspace(0.15, 0.85, lines):
            y0 = y + int(f * tile); x0 = x + int(f * tile)
            # start from the tile corner opposite the traverse direction
            y0 = y if np.sin(th) >= 0 else y + tile - 1
            x0 = x + int(f * tile) if abs(np.sin(th)) > abs(np.cos(th)) else x
            if abs(np.sin(th)) <= abs(np.cos(th)):
                y0 = y + int(f * tile)
            prof, n = sample_line(img, y0, x0, th, tile * 1.35)
            if n < tile * 0.6:
                continue
            cross += count_crossings(prof); length += n
        if cross >= 3 and length > 0:
            dens = cross / length                 # crossings per pixel
            if best is None or dens > best[0]:
                best = (dens, th, cross, length)
    if best is None:
        return None
    dens, th, cross, length = best
    return {"theta_deg": float(np.degrees(th) % 180),
            "spacing_um": length * nm_px / 1000.0 / cross,
            "crossings": cross, "length_px": length}


def measure_scan(img, nm_px, tile=96):
    """Per-tile directed intercept using best_traverse()."""
    H, W = img.shape
    recs, tot_c, tot_l = [], 0, 0.0
    for y in range(0, H - tile + 1, tile):
        for x in range(0, W - tile + 1, tile):
            r = best_traverse(img, y, x, tile, nm_px)
            if r is None:
                continue
            r["fft_um"] = fft_spacing(img[y:y+tile, x:x+tile], nm_px)
            recs.append(r); tot_c += r["crossings"]; tot_l += r["length_px"]
    pooled = tot_l * nm_px / 1000.0 / tot_c if tot_c else np.nan
    return recs, pooled, tot_c, tot_l * nm_px / 1000.0
