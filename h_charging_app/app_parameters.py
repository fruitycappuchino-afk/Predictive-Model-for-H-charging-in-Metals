"""Connect the supplied reference JSON to the supplied, unchanged solver."""
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

import H_charging_predict as hcp
from parameter_schema import normalize

HERE = Path(__file__).resolve().parent

# Default charging inputs (same for every material).
DEFAULT_T_C = 25.0
DEFAULT_PPM = 50.0


class AppParameterDB(hcp.ParameterDB):
    def __init__(self, overrides=None):
        self.path = HERE / "hydrogen_trap_parameters.json"
        self.data = normalize(json.loads(self.path.read_text(encoding="utf-8")))
        self.overrides = dict(overrides or {})


def load_parameters(overrides=None):
    return AppParameterDB(overrides)


def defaults_for(material, condition):
    """Default charging inputs: 25 °C and 50 wppm for every material."""
    return dict(T_C=DEFAULT_T_C, ppm=DEFAULT_PPM)


def boundary_kind(db, material, condition):
    """'cell' if the boundary trap length is the cell spacing (IN718 AM), otherwise 'grain'."""
    choice = db.data["materials"][material].get("model_choices_from_user", {}).get(
        "characteristic_length_for_boundary_traps")
    if isinstance(choice, dict):
        choice = choice.get("AM" if condition.startswith("AM") else "wrought")
    return "cell" if choice == "cell_spacing" else "grain"


def has_tds_traps(db, material, condition):
    """True if the JSON has TDS-fitted N_T for this condition (IN718 only)."""
    return db.get(material, f"boundary_trap.per_condition.{condition}.N_T_tds_per_m3") is not None


def microstructure_defaults(db, material, condition):
    """Grain size / cell spacing (µm) and dislocation density (m⁻²) from the JSON only; 0 where it gives none."""
    reference = db.data["materials"][material].get("microstructure_reference", {})
    key = "cell_spacing_um" if boundary_kind(db, material, condition) == "cell" else "grain_size_um"
    length = reference.get(condition, {}).get(key) if isinstance(reference.get(condition), dict) else None
    return float(length or 0.0), 0.0


def predict_with_parameters(material, condition, micro, cond, *, db, options=None, **kwargs):
    db = deepcopy(db)
    inputs = db.inputs(material)
    for key, val in inputs["lattice"].get("per_condition", {}).get(condition, {}).items():
        inputs["lattice"][key] = val
    # The JSON's k uses mA/cm²; the supplied solver expects k for A/m².
    fit = inputs["charging_fit"]
    k, m = db.get(material, "charging_fit.k"), db.get(material, "charging_fit.m")
    if fit.get("i_unit") == "mA/cm^2" and k is not None and m is not None:
        kwargs.setdefault("k", k / 10.0 ** m)
        kwargs.setdefault("m", m)
    micro = deepcopy(micro)
    volume_notes = _volume_trap_populations(db, material, micro)
    if inputs.get("dislocation_trap", {}).get("separate_trap") is False:
        micro.dislocation_density_m2 = None
    for pop in micro.precipitates:
        if db.get(material, f"precipitate_traps.{pop.phase}.always_coherent", False):
            pop.coherency_limit_m = float("inf")
            if pop.diameters_m is None:
                pop.Sv_coherent = (pop.Sv_coherent or 0.0) + (pop.Sv_incoherent or 0.0)
                pop.Sv_incoherent = 0.0
    options = deepcopy(options or hcp.TrapOptions())
    if options.include_shallow_trap is None and db.get(material, "shallow_trap_tds.include_in_microstructure"):
        options.include_shallow_trap = True
    result = hcp.predict(material, condition, micro, cond, db=db, options=options, **kwargs)
    result.warnings.extend(volume_notes)
    return result


def _volume_trap_populations(db, material, micro):
    """Incoherent carbides in linepipe are a VOLUME trap: N_T [sites/m^3] = 7.1e25 * f_v,incoherent [vol %].
    The solver only knows interface traps (N_T = S_v * Gamma / N_A), so pass f_v,incoherent in the S_v slot
    and 7.1e27 sites per unit volume fraction in the Gamma slot. Solver code is unchanged."""
    notes = []
    for pop in micro.precipitates:
        base = f"precipitate_traps.{pop.phase}.incoherent"
        inc = db.get(material, base)
        if not isinstance(inc, dict) or inc.get("type") != "volume_trap":
            continue
        per_pct = inc.get("N_T_sites_per_m3_per_vol_pct")
        if per_pct is None:
            raise hcp.MissingInputError([f"{base}.N_T_sites_per_m3_per_vol_pct"])
        if pop.diameters_m is None:          # areas already given: no size data to split by coherency
            continue
        d = np.asarray(pop.diameters_m, float)
        if pop.shape == "disc":
            V = np.pi * (d / 2) ** 2 * np.asarray(pop.thicknesses_m, float)
        else:
            V = np.pi * d ** 3 / 6
        lim = pop.coherency_limit_m if pop.coherency_limit_m is not None else db.coherency_limit_m(material, pop.phase)
        coh = d <= lim
        Sv_c, _, _ = pop.split_Sv(lim)
        f_inc = pop.volume_fraction * V[~coh].sum() / V.sum()
        pop.Sv_coherent, pop.Sv_incoherent, pop.diameters_m, pop.thicknesses_m = Sv_c, f_inc, None, None
        inc["Gamma_sites_per_m2"] = per_pct * 100.0
        if f_inc:
            notes.append(f"{pop.phase} (incoherent): volume trap, f_v = {f_inc:.3g} -> "
                         f"N_T = {per_pct * 100 * f_inc / hcp.N_A:.3g} mol/m^3 (not an interface trap).")
    return notes


F_CONST = 96485.33212        # C/mol
MOLAR_VOLUME_L = 24.47       # L/mol, ideal gas at 25 °C, 1 atm


def bubble_check(db, i_mA_cm2, total_current_mA):
    """Compare a predicted current density with our own bubble measurements (JSON 'electrolysis_cell').
    Returns the Faraday H2 rate, the visible-bubble fraction measured at that current density (per solution,
    None outside the measured range), and whether i is above the measured blanketing onset."""
    cell = db.data.get("electrolysis_cell")
    if not cell or i_mA_cm2 is None:
        return None
    area = cell["electrode"]["area_cm2"]
    onset = cell["blanketing_onset_mA_per_cm2"]["value"]
    lo, hi = cell["measured_range_mA_per_cm2"]
    h2_mol_s = None if total_current_mA is None else total_current_mA * 1e-3 / (2 * F_CONST)
    visible = {}
    for name, data in cell["per_solution"].items():
        x = np.asarray(data["current_A"], float) * 1e3 / area           # mA/cm²
        y = np.asarray(data["resolved_fraction"], float)
        visible[name] = float(np.interp(i_mA_cm2, x, y)) if x[0] <= i_mA_cm2 <= x[-1] else None
    status = ("beyond_range" if i_mA_cm2 > hi else "above_onset" if i_mA_cm2 > onset
              else "below_range" if i_mA_cm2 < lo else "ok")
    return dict(h2_mol_s=h2_mol_s, h2_mL_min=None if h2_mol_s is None else h2_mol_s * MOLAR_VOLUME_L * 1e3 * 60,
                visible=visible, onset=onset, range=(lo, hi), status=status, area_cm2=area)


def pct_maximum(db, material, condition, micro, cond, options=None):
    """Maximum total H (wppm) before a hydride / new phase forms, from the PCT alpha-phase limit in the JSON.
    C_L,max = x_max * (N_L / sites per metal atom); trapped H at that C_L is added with the same traps the model uses.
    Returns dict(total_wppm, lattice_wppm, trapped_wppm, x_max, source) or None if the JSON has no limit."""
    lim = db.data["materials"][material].get("pct_solubility_limit")
    if not lim or lim.get("x_max_H_per_metal_atom") is None:
        return None
    probe = predict_with_parameters(material, condition, micro,
        hcp.ChargingConditions(cond.T_K, cond.thickness_m, 1.0, cond.roughness_factor, cond.faces_charged),
        db=db, options=options, solve_time=False)
    N_L = probe.C_L_required_mol_m3 / probe.theta_L                 # lattice sites, mol/m^3
    rho = probe.C_target_mol_m3 * hcp.M_H / 1e-6                    # kg/m^3 (target was 1 wppm)
    CL_max = lim["x_max_H_per_metal_atom"] * N_L / lim["sites_per_metal_atom"]
    th = CL_max / N_L
    trapped = 0.0
    for t in probe.traps:
        K = t["K"]
        trapped += t["N_T_mol_m3"] * K * th / (1 + (K - 1) * th)
    to_ppm = lambda c: c * hcp.M_H / rho * 1e6
    return dict(total_wppm=to_ppm(CL_max + trapped), lattice_wppm=to_ppm(CL_max), trapped_wppm=to_ppm(trapped),
                x_max=lim["x_max_H_per_metal_atom"], phase=lim.get("phase_formed_above"),
                system=lim.get("system_used"))


def practical_maximum(db, material):
    """Practical 100 % target (wppm) from the JSON 'practical_max_uptake' block; None if absent."""
    blk = db.data["materials"][material].get("practical_max_uptake")
    return None if not blk or blk.get("wppm") is None else dict(wppm=float(blk["wppm"]), range=blk.get("range_wppm"))
