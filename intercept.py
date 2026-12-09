"""
ASTM E112 linear intercept -- the simple version.

Draw test lines across the micrograph, count how many times each line crosses a
grain boundary, then:

    l_bar = (total test line length) / (total intercepts)
    ASTM G = -6.6439 * log10(l_bar in mm) - 3.288

Two ways to run it:

  1. MANUAL (recommended -- your eye beats any filter on faint boundaries)
       python intercept.py img.png 1.0 --crop-bottom 26
     writes img_grid.png with numbered lines. Count crossings on each line, then
       python intercept.py img.png 1.0 --crop-bottom 26 --counts 8,7,9,6,8,7,10,8,7,9

  2. AUTO (quick ballpark, less reliable)
       python intercept.py img.png 1.0 --crop-bottom 26 --auto
"""
import argparse, os
import numpy as np
from PIL import Image, ImageDraw


def astm_G(l_bar_um):
    return -6.6439 * np.log10(l_bar_um / 1000.0) - 3.288


def load(path, crop_bottom):
    im = Image.open(path).convert("RGB")
    if crop_bottom:
        im = im.crop((0, 0, im.width, im.height - crop_bottom))
    return im


def draw_grid(im, n, out, scale=3, margin=26):
    """Overlay n horizontal + n vertical numbered test lines.

    The image is enlarged and given a white margin so the labels sit OUTSIDE
    the micrograph -- otherwise they cover the boundaries you need to count.
    """
    W, H = im.size
    big = im.resize((W * scale, H * scale), Image.LANCZOS)
    canvas = Image.new("RGB", (W * scale + margin, H * scale + margin), (255, 255, 255))
    canvas.paste(big, (margin, margin))
    d = ImageDraw.Draw(canvas)
    for k, y in enumerate(np.linspace(H * .07, H * .93, n).astype(int)):
        yy = y * scale + margin
        d.line([(margin, yy), (W * scale + margin, yy)], fill=(255, 0, 0), width=1)
        d.text((3, yy - 5), f"H{k+1}", fill=(200, 0, 0))
    for k, x in enumerate(np.linspace(W * .07, W * .93, n).astype(int)):
        xx = x * scale + margin
        d.line([(xx, margin), (xx, H * scale + margin)], fill=(0, 110, 255), width=1)
        d.text((xx - 7, 6), f"V{k+1}", fill=(0, 80, 200))
    canvas.save(out)
    return W, H


def auto_counts(im, n, um_px, target=None, twins=False, mask_particles=True):
    """Rough automatic crossing count. Boundaries = dark ridges.

    target : resample to this um/px first. Filter scales below are in PIXELS,
             so without this they mean different PHYSICAL sizes at different
             magnifications -- which by itself makes the answer depend on
             magnification. Only ever downsamples; upsampling invents detail.
    twins  : delete long dead-straight segments (annealing twins). ASTM E112
             excludes twin boundaries. Essential for austenitic stainless,
             wrong for ferrite (no twins) and for martensite (laths are
             straight and you may want them).
    """
    from skimage import color, filters, morphology, exposure, util, transform
    from scipy import ndimage as ndi
    g = color.rgb2gray(np.asarray(im))
    if target and target > um_px:
        g = transform.rescale(g, um_px / target, anti_aliasing=True)
        um_px = target
    if mask_particles:                       # second-phase particles outshine
        med = ndi.median_filter(g, 9)        # faint boundaries and hijack Otsu
        g = np.where((g < 0.35) | (g > 0.78), med, g)
    r = filters.sato(util.invert(exposure.equalize_adapthist(g, clip_limit=0.03)),
                     sigmas=(1, 1.5, 2), black_ridges=False)
    bw = morphology.skeletonize(
        morphology.remove_small_objects(r > np.percentile(r, 85), 15))
    if twins:
        import sys, os as _os
        sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
        from grain_size import remove_twin_traces
        bw, _ = remove_twin_traces(bw)
    H, W = bw.shape
    cross = lambda v: int((np.diff(v.astype(np.int8)) == 1).sum()) + int(v[0])
    hs = [cross(bw[y]) for y in np.linspace(H * .05, H * .95, n).astype(int)]
    vs = [cross(bw[:, x]) for x in np.linspace(W * .05, W * .95, n).astype(int)]
    return hs, vs, um_px, (W, H)


def report(counts, W, H, n, um_px):
    total = sum(counts)
    length_um = (n * W + n * H) * um_px
    if total == 0:
        print("no intercepts counted"); return
    l_bar = length_um / total
    print(f"  intercepts      : {total}")
    print(f"  test line length: {length_um/1000:.2f} mm")
    print(f"  MEAN INTERCEPT  : {l_bar:.1f} um")
    print(f"  ASTM G          : {astm_G(l_bar):.1f}")
    if total < 50:
        print(f"  ! only {total} intercepts -- ASTM E112 wants >=50. Use more lines or more fields.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image"); ap.add_argument("um_per_px", type=float)
    ap.add_argument("--crop-bottom", type=int, default=0, help="databar height in px")
    ap.add_argument("--lines", type=int, default=6, help="lines per direction")
    ap.add_argument("--counts", help="comma-separated counts: all H lines then all V lines")
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--twins", action="store_true",
                    help="remove annealing-twin traces (E112 excludes them)")
    ap.add_argument("--target", type=float,
                    help="resample to this um/px first (downsample only)")
    ap.add_argument("--no-mask", action="store_true",
                    help="skip second-phase particle masking")
    a = ap.parse_args()

    im = load(a.image, a.crop_bottom)
    W, H = im.size
    print(f"{os.path.basename(a.image)}  {W}x{H} px = {W*a.um_per_px:.0f} x {H*a.um_per_px:.0f} um"
          f"  @ {a.um_per_px} um/px\n")

    if a.counts:
        report([int(c) for c in a.counts.replace(" ", "").split(",")], W, H, a.lines, a.um_per_px)
    elif a.auto:
        hs, vs = auto_counts(im, a.lines)
        print(f"  H line counts: {hs}\n  V line counts: {vs}")
        report(hs + vs, W, H, a.lines, a.um_per_px)
        print("\n  (automatic -- verify against the manual grid before quoting)")
    else:
        out = os.path.splitext(a.image)[0] + "_grid.png"
        draw_grid(im, a.lines, out)
        print(f"  wrote {out}")
        print(f"  Count boundary crossings on each of the {a.lines} red (H) and {a.lines} blue (V) lines,")
        print(f"  then re-run with:  --counts H1,H2,...,V{a.lines}")
