"""
Grain size quantification from etched micrographs (ASTM E112 + planimetric).

Two independent estimates per image:
  1. Heyn linear intercept  -> mean lineal intercept l_bar, ASTM G
  2. Watershed planimetric  -> per-grain ECD distribution, N_A, ASTM G

Calibration comes from the burned-in scale bar (or SEM metadata), never from
the file's DPI tag -- the microscope software writes a meaningless 96 dpi.
"""
import json, os, sys
import numpy as np
from PIL import Image
from skimage import color, exposure, filters, measure, morphology, segmentation, util
from scipy import ndimage as ndi

Image.MAX_IMAGE_PIXELS = None


# ---------------------------------------------------------------- calibration
def yellow_scalebar_px(rgb):
    """Length in px of the longest yellow horizontal run (Zeiss/Leica overlay)."""
    a = rgb.astype(int)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    m = (R > 170) & (G > 150) & (B < 110) & (abs(R - G) < 70)
    if m.sum() < 50:
        return None
    row = int(np.argmax(m.sum(1)))
    xs = np.where(m[row])[0]
    runs, start = [], xs[0]
    for i in range(1, len(xs)):
        if xs[i] != xs[i - 1] + 1:
            runs.append((start, xs[i - 1]))
            start = xs[i]
    runs.append((start, xs[-1]))
    s, e = max(runs, key=lambda r: r[1] - r[0])
    return e - s + 1


# ------------------------------------------------------------ boundary map
def boundary_map(gray, sigmas=(1, 2, 3), close_px=2, min_branch_px=0,
                 bright_boundaries=False):
    """Binary skeleton-ish map of etched grain boundaries (dark/ridged lines)."""
    g = exposure.equalize_adapthist(gray, clip_limit=0.02)
    # etched boundaries are dark valleys -> invert so they become ridges.
    # In SEM of ferrite/pearlite the boundary carbide network images BRIGHT,
    # so no inversion is wanted there.
    src_img = g if bright_boundaries else util.invert(g)
    ridge = filters.sato(src_img, sigmas=sigmas, black_ridges=False)
    ridge = exposure.rescale_intensity(ridge, out_range=(0, 1))
    bw = ridge > filters.threshold_otsu(ridge)
    bw = morphology.remove_small_objects(bw, 30)
    bw = morphology.binary_closing(bw, morphology.disk(close_px))
    return prune_spurs(morphology.skeletonize(bw),
                       min_branch_px=min_branch_px)



def _nbr_count(sk):
    k = np.ones((3, 3), np.uint8); k[1, 1] = 0
    return ndi.convolve(sk.astype(np.uint8), k, mode="constant")


def prune_spurs(sk, rounds=25, min_branch_px=0):
    """Delete dangling branches. A real grain-boundary network is fully closed,
    so any branch ending in a free end is etch-pit / scratch / noise -- not a
    boundary. Image-border pixels are anchored so genuine boundaries that leave
    the field are not eaten away."""
    sk = sk.copy()
    border = np.zeros_like(sk); border[0, :] = border[-1, :] = True
    border[:, 0] = border[:, -1] = True
    for _ in range(rounds):
        n = _nbr_count(sk)
        ends = sk & (n == 1) & ~border
        if not ends.any():
            break
        junc = sk & (n >= 3)
        segs = measure.label(sk & ~junc, connectivity=2)
        bad = set(np.unique(segs[ends]).tolist())
        if min_branch_px:
            # also drop any *short* branch, dangling or not: real grain
            # boundary facets are long, etch-pit chains are not
            for p in measure.regionprops(segs):
                if p.area < min_branch_px:
                    bad.add(p.label)
        bad = np.array(sorted(b for b in bad if b > 0))
        if bad.size == 0:
            break
        sk[np.isin(segs, bad)] = False
        sk &= _nbr_count(sk) > 0        # drop isolated leftovers
    return sk



def remove_twin_traces(sk, min_len_px=22, straight_ratio=0.10):
    """Delete annealing-twin traces before watershed.

    Twins differ from grain boundaries GEOMETRICALLY, not by intensity or
    topology -- they are long and dead straight, while grain-boundary facets
    wander. Break the skeleton at junctions and drop any segment that is both
    long and very straight (minor/major axis of its pixel cloud below
    straight_ratio). Junction pixels are kept so the network stays connected.
    """
    n = _nbr_count(sk)
    junc = sk & (n >= 3)
    segs = measure.label(sk & ~junc, connectivity=2)
    out = sk.copy()
    n_removed = 0
    for p in measure.regionprops(segs):
        if p.major_axis_length < min_len_px:
            continue
        if p.minor_axis_length / max(p.major_axis_length, 1e-9) < straight_ratio:
            out[p.coords[:, 0], p.coords[:, 1]] = False
            n_removed += 1
    return out, n_removed



def boundary_map_bse(gray, particle_lo=0.35, particle_hi=0.78, pct=85,
                     sigmas=(1, 1.5, 2)):
    """Boundary map for BSE/QBSD images carrying bright/dark second-phase particles.

    Two departures from boundary_map(), both needed on IN718-type BSE images:
      * carbides sit far outside the grain grey range and are MUCH higher
        contrast than the boundaries, so Otsu on the ridge response locks onto
        them and misses the boundaries entirely. Mask them by ABSOLUTE
        intensity and inpaint with a local median. (Do NOT mask on deviation
        from the median -- that catches the boundaries too.)
      * threshold the ridge response by percentile, not Otsu.
    Spur pruning is deliberately NOT applied: these networks are open, and
    pruning would delete essentially all of it.
    """
    med = ndi.median_filter(gray, 9)
    particles = morphology.binary_dilation(
        (gray < particle_lo) | (gray > particle_hi), morphology.disk(2))
    gi = np.where(particles, med, gray)
    ridge = filters.sato(util.invert(exposure.equalize_adapthist(gi, clip_limit=0.03)),
                         sigmas=sigmas, black_ridges=False)
    ridge = exposure.rescale_intensity(ridge, out_range=(0, 1))
    bw = morphology.binary_closing(ridge > np.percentile(ridge, pct),
                                   morphology.disk(1))
    bw = morphology.remove_small_objects(bw, 15)
    return morphology.skeletonize(bw), particles.mean()


# --------------------------------------------------- method 1: E112 intercept
def linear_intercept(bnd, um_px, n_lines=25):
    """Heyn intercept on horizontal + vertical test lines. Returns dict."""
    h, w = bnd.shape
    total_len_px, total_int = 0.0, 0

    def count(line):
        # count runs of True = boundary crossings
        d = np.diff(line.astype(np.int8))
        return int((d == 1).sum()) + (1 if line[0] else 0)

    for r in np.linspace(0.02 * h, 0.98 * h, n_lines).astype(int):
        total_int += count(bnd[r, :]); total_len_px += w
    for c in np.linspace(0.02 * w, 0.98 * w, n_lines).astype(int):
        total_int += count(bnd[:, c]); total_len_px += h

    if total_int == 0:
        return None
    l_um = (total_len_px * um_px) / total_int
    return {"n_intercepts": total_int,
            "test_line_mm": total_len_px * um_px / 1000.0,
            "l_bar_um": l_um,
            "ASTM_G": -6.643856 * np.log10(l_um / 1000.0) - 3.288}


# ------------------------------------------------- method 2: watershed / area
def planimetric(bnd, um_px, min_area_px=200):
    """Watershed grains from the boundary map; edge-touching grains dropped."""
    interior = ~bnd
    dist = ndi.distance_transform_edt(interior)
    seeds = measure.label(morphology.h_maxima(dist, 2) & interior)
    lab = segmentation.watershed(-dist, seeds, mask=interior)
    lab = segmentation.clear_border(lab)

    areas_um2, ecd_um = [], []
    for p in measure.regionprops(lab):
        if p.area < min_area_px:
            continue
        a = p.area * um_px ** 2
        areas_um2.append(a)
        ecd_um.append(2.0 * np.sqrt(a / np.pi))
    if len(ecd_um) < 10:
        return None, lab

    areas_um2 = np.asarray(areas_um2); ecd_um = np.asarray(ecd_um)
    n_a_mm2 = 1e6 / areas_um2.mean()          # grains per mm^2
    return {"n_grains": len(ecd_um),
            "ECD_mean_um": float(ecd_um.mean()),
            "ECD_sd_um": float(ecd_um.std(ddof=1)),
            "ECD_median_um": float(np.median(ecd_um)),
            "ECD_d10_um": float(np.percentile(ecd_um, 10)),
            "ECD_d90_um": float(np.percentile(ecd_um, 90)),
            "area_wtd_ECD_um": float((ecd_um * areas_um2).sum() / areas_um2.sum()),
            "N_A_per_mm2": float(n_a_mm2),
            "ASTM_G": float(3.321928 * np.log10(n_a_mm2) - 2.954)}, lab


# ------------------------------------------------------------------- driver
def analyse(path, um_px, crop_bottom=0, n_lines=25, bright_boundaries=False):
    im = Image.open(path).convert("RGB")
    a = np.asarray(im)
    if crop_bottom:
        a = a[:-crop_bottom]
    gray = color.rgb2gray(a)
    bnd = boundary_map(gray, bright_boundaries=bright_boundaries)
    res = {"file": os.path.basename(path), "um_per_px": um_px,
           "field_um2": gray.size * um_px ** 2}
    res["intercept"] = linear_intercept(bnd, um_px, n_lines)
    pl, lab = planimetric(bnd, um_px)
    res["planimetric"] = pl
    return res, gray, bnd, lab


if __name__ == "__main__":
    cfg = json.load(open(sys.argv[1]))
    out = []
    for item in cfg:
        r, *_ = analyse(item["path"], item["um_per_px"],
                        crop_bottom=item.get("crop_bottom", 0))
        out.append(r)
        i, p = r["intercept"], r["planimetric"]
        print(f"{r['file']:24s} {r['um_per_px']:7.4f} um/px", end="  ")
        if i: print(f"| E112 l={i['l_bar_um']:6.1f}um G={i['ASTM_G']:4.1f} (n={i['n_intercepts']})", end="  ")
        if p: print(f"| ECD={p['ECD_mean_um']:6.1f}+-{p['ECD_sd_um']:.1f}um G={p['ASTM_G']:4.1f} (n={p['n_grains']})", end="")
        print()
    json.dump(out, open("grain_size_results.json", "w"), indent=2)
