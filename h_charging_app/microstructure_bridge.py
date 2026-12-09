"""Run existing SLP grain/cell scripts in an isolated, noninteractive worker."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent


def run_measurement(data, name, material, kind):
    with tempfile.TemporaryDirectory(prefix="slp_micro_") as folder:
        work = Path(folder)
        source = work / Path(name).name
        source.write_bytes(data)
        try:
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                str(source), str(work), material, kind], capture_output=True, text=True,
                timeout=180, env={**os.environ, "MPLBACKEND": "Agg"})
            if result.returncode:
                return {"ok": False, "error": result.stderr[-2000:] or result.stdout[-2000:]}
            report = json.loads((work / "result.json").read_text())
            report["images"] = {key: (work / name).read_bytes() for key, name in
                (("Measurement overlay", "overlay.png"), ("Scale-bar check", "scale.png"))
                if (work / name).exists()}
            return {"ok": True, **report}
        except (subprocess.TimeoutExpired, OSError, ValueError) as exc:
            return {"ok": False, "error": str(exc)}


def worker(source, folder, material, kind):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "auto_scale"))
    import microcal as mc
    import grain_size as gs
    import cell_size as cs

    mc._ask_bar_value = lambda *args, **kwargs: None
    work = Path(folder)
    cal, gray, end = mc.get_calibration(source, "um", check_png=str(work / "scale.png"))
    gray = gray[:end] / 255.0
    report = {"kind": kind, "pixel_size_um": cal.px_size, "calibration": cal.source}
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.imshow(gray, cmap="gray")
    if kind == "cell":
        rows, length, count, _ = cs.measure_scan(gray, cal.px_size * 1000)
        if not np.isfinite(length) or length <= 0:
            raise ValueError("No cell spacing resolved. Use a higher-resolution calibrated SEM image.")
        report.update(length_um=float(length), crossings=int(count), tiles=len(rows),
                      method="Directed cell-wall intercept (cell_size.measure_scan)")
        for y in range(0, gray.shape[0] - 96 + 1, 96):
            for x in range(0, gray.shape[1] - 96 + 1, 96):
                row = cs.best_traverse(gray, y, x, 96, cal.px_size * 1000)
                if row:
                    theta = np.radians(row["theta_deg"])
                    ax.plot([x + 48 - 30*np.cos(theta), x + 48 + 30*np.cos(theta)],
                            [y + 48 - 30*np.sin(theta), y + 48 + 30*np.sin(theta)], color="lime", lw=1)
    else:
        boundaries = gs.boundary_map(gray, bright_boundaries=material == "linepipe_steel")
        if material == "SS316":
            boundaries, _ = gs.remove_twin_traces(boundaries)
        intercept = gs.linear_intercept(boundaries, cal.px_size)
        if not intercept or intercept["l_bar_um"] <= 0:
            raise ValueError("No grain boundaries resolved. Use an etched, calibrated grain image.")
        report.update(length_um=float(intercept["l_bar_um"]), crossings=int(intercept["n_intercepts"]),
                      ASTM_G=float(intercept["ASTM_G"]), method="ASTM E112 mean lineal intercept")
        ax.contour(boundaries, levels=[.5], colors=["lime"], linewidths=.4)
    ax.set_title(f"{kind.title()} size: {report['length_um']:.4g} µm")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(work / "overlay.png", dpi=130)
    plt.close(fig)
    (work / "result.json").write_text(json.dumps(report))


if __name__ == "__main__":
    worker(*sys.argv[1:])
