"""
Precipitate size from dark-field TEM.

Measures bright second-phase particles on a dark matrix: major axis (disc
diameter), minor axis (thickness), aspect ratio and areal number density.

Calibration comes from the burned-in scale bar. Written for the IN718 STA
gamma'' dark-field image; the background-flattening step assumes the
precipitates are BRIGHT and the illumination varies smoothly (bend contours).
"""
import numpy as np
from PIL import Image
from skimage import exposure, filters, measure, morphology, segmentation
from scipy import ndimage as ndi


def white_scalebar_px(gray, thresh=250, min_run=50):
    """Longest fully-solid white horizontal run = the scale bar."""
    m = gray >= thresh
    best = (0, None)
    for r in range(m.shape[0]):
        xs = np.where(m[r])[0]
        if xs.size < min_run:
            continue
        if xs.size == xs.max() - xs.min() + 1:      # solid, no gaps
            if xs.size > best[0]:
                best = (int(xs.size), r)
    return best


def measure_precipitates(path, nm_px, crop_bottom=90, min_area_nm2=4.0,
                         bg_sigma=25, close_px=1, smooth_sigma=2.0):
    g = np.asarray(Image.open(path).convert("L")).astype(float)
    if crop_bottom:
        g = g[:-crop_bottom]

    # flatten bend-contour / thickness illumination before thresholding,
    # otherwise Otsu just segments the bright half of the foil
    # 1. denoise FIRST -- this image is shot-noise limited and Otsu on raw
    #    noise produces a speckled, fully-connected mask
    sm = ndi.gaussian_filter(g, smooth_sigma)
    # 2. remove the bend-contour / foil-thickness illumination gradient
    bg = ndi.gaussian_filter(sm, bg_sigma)
    flat = exposure.rescale_intensity(sm - bg, out_range=(0.0, 1.0))

    bw = flat > filters.threshold_otsu(flat)
    bw = morphology.binary_closing(bw, morphology.disk(close_px))
    bw = morphology.remove_small_objects(bw, int(min_area_nm2 / nm_px ** 2))
    # NB: do NOT binary_fill_holes() the whole frame -- on a connected noisy
    # mask it floods the entire image. Close small interior holes only.
    bw = morphology.remove_small_holes(bw, int(min_area_nm2 / nm_px ** 2))

    # split touching precipitates
    dist = ndi.distance_transform_edt(bw)
    seeds = measure.label(morphology.h_maxima(dist, 1.5) & bw)
    lab = segmentation.watershed(-dist, seeds, mask=bw)
    lab = segmentation.clear_border(lab)

    rows = []
    for p in measure.regionprops(lab):
        if p.minor_axis_length < 2 or p.major_axis_length < 3:
            continue
        rows.append({"major_nm": p.major_axis_length * nm_px,
                     "minor_nm": p.minor_axis_length * nm_px,
                     "area_nm2": p.area * nm_px ** 2,
                     "ecd_nm": 2 * np.sqrt(p.area * nm_px ** 2 / np.pi),
                     "aspect": p.major_axis_length / max(p.minor_axis_length, 1e-9)})
    field_nm2 = g.size * nm_px ** 2
    return rows, field_nm2, bw, lab


if __name__ == "__main__":
    import os, json, sys
    path = sys.argv[1]; nm_px = float(sys.argv[2])
    rows, field, bw, lab = measure_precipitates(path, nm_px)
    a = lambda k: np.array([r[k] for r in rows])
    maj, mnr, asp, ar = a("major_nm"), a("minor_nm"), a("aspect"), a("area_nm2")
    print(f"n = {len(rows)} precipitates   field = {field/1e6:.4f} um^2")
    for nm, v in [("major axis (disc diameter)", maj), ("minor axis (thickness)", mnr),
                  ("aspect ratio", asp), ("ECD", a("ecd_nm"))]:
        print(f"  {nm:28s} mean {v.mean():7.2f}  sd {v.std(ddof=1):6.2f}  "
              f"median {np.median(v):7.2f}  d10 {np.percentile(v,10):6.2f}  d90 {np.percentile(v,90):6.2f}")
    print(f"  areal number density        {len(rows)/field*1e6:.1f} per um^2")
    print(f"  area fraction (projected)   {ar.sum()/field*100:.2f} %")
