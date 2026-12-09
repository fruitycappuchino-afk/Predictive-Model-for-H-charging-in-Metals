"""
tem_bridge.py - runs the project's TEM precipitate scripts (slp/auto_scale/tem_precipitates.py and its
modules) from the Streamlit app and turns their per-particle output into inputs for H_charging_predict.

The TEM code is used unchanged. It is found in this order: $TEM_SCRIPTS_DIR, this folder, ./auto_scale,
../auto_scale (so the app can sit next to auto_scale inside slp/).

What it returns per particle group (sizes in nm):
  x65    one group  "carbide discs"  : 2a (edge-on length or face-on ECD), 2b (edge-on only)
  in718  two groups "gamma'' edge-on": 2a = D_fwhm, 2b = t_fwhm (dashes, both edge-on variants)
                    "round"          : ECD (gamma' + face-on gamma'' - not separable by shape alone)
"""
from __future__ import annotations

import contextlib
import io
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
NEEDED = ("tem_precipitates.py", "microcal.py", "particles.py", "precipitate_size.py")

GROUPS = {   # profile -> [(group key, label, shape)]
    "x65": [("discs", "NbC/TiC discs (all particles)", "disc")],
    "in718": [("gpp", "γ″ edge-on discs (dashes)", "disc"),
              ("round", "round: γ′ + face-on γ″", "sphere")],
}


def find_tem_dir() -> Path | None:
    cands = [os.environ.get("TEM_SCRIPTS_DIR"), APP_DIR, APP_DIR / "auto_scale", APP_DIR.parent / "auto_scale"]
    for c in cands:
        if c and all((Path(c) / f).exists() for f in NEEDED):
            return Path(c)
    return None


def profile_for(material: str) -> str | None:
    m = material.lower()
    if "718" in m:
        return "in718"
    if "pipe" in m or "x65" in m or "x70" in m or "x80" in m:
        return "x65"
    return None


def _load_modules(tem_dir: Path):
    if str(tem_dir) not in sys.path:
        sys.path.insert(0, str(tem_dir))
    import microcal as mc            # noqa: E402
    import tem_precipitates as T     # noqa: E402
    mc._ask_bar_value = lambda *a, **k: None    # never block on input() inside the web app
    return T


def run_tem(image_bytes: bytes, filename: str, sample: str, tem_dir: str,
            px_nm: float | None = None, bar: str | None = None, roi: str = "none") -> dict:
    """Run tem_precipitates.main on one image. Returns a plain dict (cache-friendly)."""
    T = _load_modules(Path(tem_dir))
    work = Path(tempfile.mkdtemp(prefix="tem_"))
    img = work / Path(filename).name
    img.write_bytes(image_bytes)
    out = work / "out"
    argv = [str(img), "--sample", sample, "--out", str(out)]
    if px_nm:
        argv += ["--px-size", f"{px_nm}", "nm"]
    if bar:
        parts = bar.replace("µ", "u").split()
        if len(parts) == 2:
            argv += ["--bar", parts[0], parts[1]]
    if sample == "in718" and roi in ("auto", "square"):
        argv += ["--roi", roi]

    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log):
            S = T.main(argv)
    except (RuntimeError, SystemExit) as e:
        return dict(ok=False, error=str(e), log=log.getvalue())
    txt = log.getvalue()
    stem = img.stem

    def _read(name):
        p = out / f"{stem}_{name}"
        return p.read_bytes() if p.exists() else None

    summary = (out / f"{stem}_summary.txt").read_text() if (out / f"{stem}_summary.txt").exists() else txt
    m = re.search(r"calibration: ([0-9.eE+-]+) nm/px", summary)
    px = float(m.group(1)) if m else None

    groups = {}
    if sample == "x65":
        d = pd.read_csv(out / f"{stem}_discs.csv")
        groups["discs"] = pd.DataFrame({
            "diameter_nm": d["diameter_2a_nm"].astype(float),
            "thickness_nm": pd.to_numeric(d["thickness_2b_nm"], errors="coerce"),
            "edge_on": d["class"].eq("edge-on")})
        area_um2 = float(S["frame_um2"])
        n_counted = {"discs": int(S["n_counted"])}
    else:
        d = pd.read_csv(out / f"{stem}_particles.csv")
        hv = d[d["variant"].isin(["h", "v"])]
        rd = d[d["variant"] == "round"]
        groups["gpp"] = pd.DataFrame({"diameter_nm": hv["D_fwhm_nm"].astype(float),
                                      "thickness_nm": hv["t_fwhm_nm"].astype(float), "edge_on": True})
        groups["round"] = pd.DataFrame({"diameter_nm": rd["D_mask_nm"].astype(float),
                                        "thickness_nm": np.nan, "edge_on": False})
        groups = {k: g.replace([np.inf, -np.inf], np.nan).dropna(subset=["diameter_nm"]) for k, g in groups.items()}
        m = re.search(r"\[region\].*?= ([0-9.eE+-]+) um\^2", summary)
        if m:
            area_um2 = float(m.group(1))
        else:                                    # whole analysed image
            m = re.search(r"\[crop\] analysing rows 0-(\d+) of", txt)
            from PIL import Image
            W, H = Image.open(img).size
            rows = int(m.group(1)) if m else H
            area_um2 = rows * W * (px or np.nan) ** 2 * 1e-6
        n_counted = {k: len(g) for k, g in groups.items()}

    images = {k: _read(f) for k, f in (("overlay", "overlay.png"), ("lines", "lines.png"),
                                       ("scalebar", "scalebar_check.png"))}
    return dict(ok=True, sample=sample, px_nm=px, area_um2=area_um2, n_counted=n_counted,
                groups={k: g.to_dict("list") for k, g in groups.items()},
                summary=summary, log=txt, images=images)


def volume_fraction(group: pd.DataFrame, shape: str, n_counted: int, area_um2: float, foil_nm: float):
    """f_v = N_V * mean particle volume,  N_V = N_A / (t_foil + mean 2a)  (projection correction).
    Discs without a thickness (face-on) get 2b = 2a / median edge-on aspect. Returns (f_v, notes)."""
    notes = []
    d = group["diameter_nm"].to_numpy(float)
    if shape == "disc":
        t = group["thickness_nm"].to_numpy(float)
        have = np.isfinite(t) & (t > 0)
        if not have.any():
            raise ValueError("no edge-on particle has a thickness, so disc volumes cannot be estimated")
        if (~have).any():
            ar = float(np.median(d[have] / t[have]))
            t = np.where(have, t, d / ar)
            notes.append(f"{(~have).sum()} particles without a measured thickness (face-on, or FWHM failed): "
                         f"2b set from the median measured aspect 2a/2b = {ar:.2g}")
        V = np.pi * (d / 2) ** 2 * t
    else:
        V = np.pi * d ** 3 / 6
    N_A = n_counted / (area_um2 * 1e6)                     # per nm^2
    N_V = N_A / (foil_nm + d.mean())                       # per nm^3
    return float(N_V * V.mean()), notes


def population_inputs(group: pd.DataFrame, shape: str, aspect_fill: bool = True):
    """Diameters / thicknesses in metres for PrecipitatePopulation (face-on discs get the imputed 2b)."""
    d = group["diameter_nm"].to_numpy(float)
    if shape != "disc":
        return list(d * 1e-9), None
    t = group["thickness_nm"].to_numpy(float)
    have = np.isfinite(t) & (t > 0)
    if (~have).any():
        ar = float(np.median(d[have] / t[have]))
        t = np.where(have, t, d / ar)
    return list(d * 1e-9), list(t * 1e-9)
