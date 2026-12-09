"""Run the app's default cases and check them.
    python check_defaults.py
1. JSON completeness for all three materials.
2. Each default case: model output vs an independent hand calculation (same equations, computed separately).
3. Physics/validation: model vs the measured data stored in the JSON.
PASS = agrees; FLAG = runs, but disagrees with measured data (a model/parameter issue, not a code bug)."""
from copy import deepcopy

import numpy as np

import H_charging_predict as hcp
from app_parameters import (DEFAULT_PPM, DEFAULT_T_C, has_tds_traps, load_parameters, microstructure_defaults,
                            predict_with_parameters)

CASES = [("IN718", "wrought"), ("IN718", "AM_random_average"), ("SS316", "wrought"), ("SS316", "AM"),
         ("linepipe_steel", "as_received")]
MANUAL_EXAMPLE_UM = 10.0   # only where the JSON gives no grain size (SS316, linepipe): an example manual input

R, M_H = 8.314462618, 1.008e-3
rows = []


def check(case, what, model, expected, ok, note=""):
    rows.append((case, what, model, expected, "PASS" if ok else "FLAG", note))


def slab_t95(D, half_thickness):
    """Constant-D slab, both faces at C_s: time for the centre to reach 95 % (Crank series)."""
    def centre(tau):
        n = np.arange(200)
        return 1 - (4 / np.pi) * np.sum((-1) ** n / (2 * n + 1) * np.exp(-((2 * n + 1) * np.pi / 2) ** 2 * tau))
    from scipy.optimize import brentq
    return brentq(lambda tau: centre(tau) - 0.95, 1e-3, 10) * half_thickness ** 2 / D


db = load_parameters()

# 1. JSON completeness --------------------------------------------------------------------------
for mat in ("IN718", "SS316", "linepipe_steel"):
    present = mat in db.materials
    check(mat, "JSON: material present", present, True, present)
    for key in ("charging_fit.k", "charging_fit.m", "lattice.N_L_mol_per_m3", "lattice.density_kg_per_m3"):
        v = db.get(mat, key)
        check(mat, f"JSON: {key}", v, "> 0", v is not None and v > 0)

# 2. default cases vs hand calculation ----------------------------------------------------------
results = {}
for mat, cond in CASES:
    L_um, rho_d = microstructure_defaults(db, mat, cond)
    d = dict(T_C=DEFAULT_T_C, ppm=DEFAULT_PPM)
    mode = "tds_fit" if has_tds_traps(db, mat, cond) else "microstructure"
    case = f"{mat}/{cond}"
    if not L_um:
        try:
            predict_with_parameters(mat, cond, hcp.Microstructure(), hcp.ChargingConditions(
                d["T_C"] + 273.15, 0.5e-3, d["ppm"]), db=db, options=hcp.TrapOptions(density_mode=mode))
            stops = False
        except hcp.MissingInputError:
            stops = True
        check(case, "reference default stops: no grain size in JSON", stops, True, stops)
        L_um = MANUAL_EXAMPLE_UM
        case += f" (manual L={L_um:g} µm)"
    res = predict_with_parameters(mat, cond,
        hcp.Microstructure(boundary_length_scale_m=L_um * 1e-6, dislocation_density_m2=rho_d or None),
        hcp.ChargingConditions(d["T_C"] + 273.15, 0.5e-3, d["ppm"]), db=db,
        options=hcp.TrapOptions(density_mode=mode))
    results[(mat, cond)] = (res, d["T_C"])
    T = d["T_C"] + 273.15
    lat = dict(db.inputs(mat)["lattice"]); lat.update(lat.get("per_condition", {}).get(cond, {}))
    rho, D0, EL = lat["density_kg_per_m3"], lat["D0_m2_per_s"], lat["E_L_kJ_mol"] * 1e3
    k, m = db.get(mat, "charging_fit.k"), db.get(mat, "charging_fit.m")
    C_t = d["ppm"] * 1e-6 * rho / M_H
    i_hand = (res.C_L_required_mol_m3 / k) ** (1 / m)
    D_hand = D0 * np.exp(-EL / (R * T))
    stored = res.C_L_required_mol_m3 + sum(t["C_T_mol_m3"] for t in res.traps)
    check(case, "C_target = ppm·ρ/M_H (mol/m³)", res.C_target_mol_m3, C_t, abs(res.C_target_mol_m3 / C_t - 1) < 1e-9)
    check(case, "mass balance C_L + ΣC_T = C_target", stored, C_t, abs(stored / C_t - 1) < 1e-6)
    check(case, "i = (C_L/k)^(1/m) (mA/cm²)", res.i_mA_cm2, i_hand, abs(res.i_mA_cm2 / i_hand - 1) < 1e-9)
    check(case, "D_L = D0·exp(-E_L/RT) (m²/s)", res.D_L_m2_s, D_hand, abs(res.D_L_m2_s / D_hand - 1) < 1e-9)
    trapped = 1 - res.C_L_required_mol_m3 / res.C_target_mol_m3
    if trapped < 0.05:   # traps negligible -> analytic constant-D slab time applies
        t_hand = slab_t95(res.D_eff_m2_s, 0.25e-3)
        check(case, "time vs analytic slab (h), traps < 5 %", res.time_h, t_hand / 3600,
              abs(res.time_s / t_hand - 1) < 0.05)
    check(case, "current density in lab range 0.1–500 mA/cm²", res.i_mA_cm2, "0.1–500", 0.1 <= res.i_mA_cm2 <= 500)

# 3. physics / validation against measured data in the JSON ---------------------------------------
val = db.data["materials"]["IN718"]["validation_data"]
i_meas = val["charging"]["current_density_mA_per_cm2"] * 10.0          # A/m²
for cond, meas_key in (("wrought", "wrought"), ("AM_random_average", "AM_parallel_BD")):
    dbc = deepcopy(db); inp = dbc.inputs("IN718")
    inp["lattice"].update(inp["lattice"]["per_condition"][cond])
    need = hcp._Need()
    mat = hcp.build_material(dbc, "IN718", need)
    L_um, _ = microstructure_defaults(dbc, "IN718", cond)         # JSON grain size; no rho_d in the JSON
    traps, _ = hcp.build_traps(dbc, "IN718", cond, hcp.Microstructure(boundary_length_scale_m=L_um * 1e-6), need,
                               hcp.TrapOptions(density_mode="microstructure", include_shallow_trap=False))
    k_A = dbc.get("IN718", "charging_fit.k") / 10 ** dbc.get("IN718", "charging_fit.m")
    C_L = hcp.lattice_conc_from_current(i_meas, k_A, dbc.get("IN718", "charging_fit.m"))
    C_tot = float(hcp.total_conc(C_L, mat, traps, 363.15))
    ppm_pred, ppm_meas = hcp.mol_m3_to_ppm(C_tot, mat), val["plateau_H_content_wppm"][meas_key]
    check(f"IN718/{cond}", "H at 5 mA/cm², 90 °C (wppm) vs measured plateau", ppm_pred, ppm_meas,
          abs(ppm_pred / ppm_meas - 1) < 0.3, "model below measured plateau (charging law k / trap density)")
    t = hcp.charging_time(C_L, C_tot, mat, traps, 363.15, 0.5e-3) / 86400
    check(f"IN718/{cond}", "time to 95 % at 5 mA/cm² (days) vs plateau 4–7 d", t, "4–7", 2 <= t <= 14,
          "forward run at the measured current")

perm = db.data["materials"]["linepipe_steel"]["lattice"]["permeation_validation_targets"]
res, T_C = results[("linepipe_steel", "as_received")]
T = T_C + 273.15
targets = [v["D0_m2_per_s"] * np.exp(-v["E_kJ_mol"] * 1e3 / (R * T)) for k, v in perm.items() if k != "note"]
check("linepipe_steel/default", "D_eff (m²/s) vs permeation D_eff range", res.D_eff_m2_s,
      f"{min(targets):.2g}–{max(targets):.2g}", min(targets) / 3 <= res.D_eff_m2_s <= max(targets) * 3,
      "JSON traps too shallow/sparse; no carbides in default")

# report ------------------------------------------------------------------------------------------
fmt = lambda v: f"{v:.4g}" if isinstance(v, float) else str(v)
w = max(len(r[1]) for r in rows)
for case, what, model, exp, status, note in rows:
    print(f"{status:4}  {case:28} {what:{w}}  model={fmt(model):>11}  expected={fmt(exp):>11}  {note}")
n_flag = sum(r[4] == "FLAG" for r in rows)
print(f"\n{len(rows) - n_flag} PASS, {n_flag} FLAG")
