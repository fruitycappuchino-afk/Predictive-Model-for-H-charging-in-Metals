"""JSON information shown in the app: flags, validity ranges, charging law, and validation data."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags

import H_charging_predict as hcp
from app_parameters import prepare_inputs


_trapz = getattr(np, "trapezoid", None) or np.trapz


def raw(db, material):
    return db.data["materials"][material]


def json_flags(db, material):
    """[(flag id, text or None)] for every flag the material's entries refer to."""
    ids = set()

    def walk(node):
        if isinstance(node, dict):
            if node.get("status") == "not_used":
                return                                # flag sits on a value the model does not use
            for key, val in node.items():
                if key == "flags" and isinstance(val, list):
                    ids.update(v for v in val if isinstance(v, str))
                else:
                    walk(val)
    walk(raw(db, material))
    text = db.data.get("flags", {})
    if material == "linepipe_steel":
        ids.update({"F17"})                       # stated validity range of ferrite D0/E_L
    return [(i, text.get(i)) for i in sorted(ids)]


def temperature_range_C(db, material):
    """Valid temperature range of the lattice diffusion data, or None if the JSON gives none."""
    def walk(node):
        if isinstance(node, dict):
            r = node.get("valid_T_range_C")
            if isinstance(r, list) and len(r) == 2:
                return r
            for val in node.values():
                found = walk(val)
                if found:
                    return found
        return None
    return walk(raw(db, material).get("lattice", {}))


def charging_law_text(db, material):
    law = raw(db, material).get("charging_law", {})
    val = lambda v: v.get("value") if isinstance(v, dict) else v
    k, m = val(law.get("k")), val(law.get("m"))
    unit = law.get("C_L_unit", "")
    return (f"C_L = {k:g} · i^{m:g}  (C_L in {unit}, i in {law.get('i_unit', '')}) · "
            f"status: {law.get('status', '—')}")


def uptake_curve(material, condition, micro, *, db, options, i_mA_cm2, T_K, thickness_m, faces, days,
                 **extras):
    """Mean total H (wppm) vs time for galvanostatic charging at i: surface C_L = k i^m, 1-D slab,
    dC_L/dt = D_eff(C_L) d²C_L/dx². Uses the same traps as the main calculation."""
    cond = hcp.ChargingConditions(T_K=T_K, thickness_m=thickness_m, ppm_target=1.0, faces_charged=faces)
    dbp, micro, options, k, m, _ = prepare_inputs(material, condition, micro, cond, db=db, options=options,
                                                  **extras)
    need = hcp._Need()
    mat = hcp.build_material(dbp, material, need)
    traps, _ = hcp.build_traps(dbp, material, condition, micro, need, options)
    need.raise_if_any()
    C_s = hcp.lattice_conc_from_current(i_mA_cm2 * 10.0, k, m)
    n = 80
    length = thickness_m / 2 if faces == 2 else thickness_m
    x = np.linspace(0, length, n)
    dx = x[1]

    def rhs(t, C):
        Cb = C.copy()
        Cb[-1] = C_s
        lap = np.empty_like(Cb)
        lap[1:-1] = (Cb[2:] - 2 * Cb[1:-1] + Cb[:-2]) / dx ** 2
        lap[0] = 2 * (Cb[1] - Cb[0]) / dx ** 2
        lap[-1] = 0.0
        return hcp.D_eff(Cb, mat, traps, T_K) * lap

    C0 = np.full(n, 1e-9)
    C0[-1] = C_s
    t_eval = np.asarray(days, float) * 86400.0
    sol = solve_ivp(rhs, (0, t_eval[-1]), C0, method="BDF", t_eval=t_eval, rtol=1e-6, atol=1e-10,
                    jac_sparsity=diags([np.ones(n - 1), np.ones(n), np.ones(n - 1)], [-1, 0, 1]))
    mean = [_trapz(hcp.total_conc(C, mat, traps, T_K), x) / length for C in sol.y.T]
    plateau = float(hcp.total_conc(C_s, mat, traps, T_K))
    return (np.array([hcp.mol_m3_to_ppm(c, mat) for c in mean]), hcp.mol_m3_to_ppm(plateau, mat), C_s)


def measured_uptake(db, material, condition):
    """Measured H vs time from the JSON for this condition (AM_random_average -> both AM orientations)."""
    val = raw(db, material).get("validation_data", {})
    series = val.get("H_content_wppm_vs_days")
    if not series:
        return None
    keys = [condition] if condition in series else [k for k in series if k.startswith("AM")] \
        if condition.startswith("AM") else []
    if not keys:
        return None
    ch, sp = val.get("charging", {}), val.get("specimen", {})
    return dict(days=series["days"], series={k: series[k] for k in keys},
                plateau={k: val.get("plateau_H_content_wppm", {}).get(k) for k in keys},
                i_mA_cm2=ch.get("current_density_mA_per_cm2"), T_C=ch.get("temperature_C"),
                electrolyte=ch.get("electrolyte"), plateau_days=ch.get("plateau_reached_after_days"),
                thickness_mm=sp.get("ground_to_final_thickness_mm"))


def permeation_comparison(db, material, T_K, D_eff_model, D_eff_low):
    targets = raw(db, material).get("lattice", {}).get("permeation_validation_targets")
    if not targets:
        return None
    rows = []
    for name, v in targets.items():
        if not isinstance(v, dict):
            continue
        D = v["D0_m2_per_s"] * np.exp(-v["E_kJ_mol"] * 1e3 / (hcp.R * T_K))
        rows.append({"Permeation fit (JSON)": name.replace("_", " "), "D_eff target (m²/s)": D,
                     "model / target (at final C_L)": D_eff_model / D,
                     "model / target (low C_L)": D_eff_low / D})
    return rows
