"""Connect the supplied reference JSON to the supplied, unchanged solver."""
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

import H_charging_predict as hcp
from parameter_schema import normalize

HERE = Path(__file__).resolve().parent
# Keys the JSON marks as run-time inputs (entered in the app), not missing data.
RUNTIME_KEYS = {"rho_d_m-2"}


class AppParameterDB(hcp.ParameterDB):
    def __init__(self, overrides=None):
        self.path = HERE / "hydrogen_trap_parameters.json"
        self.data = normalize(json.loads(self.path.read_text(encoding="utf-8")))
        self.overrides = dict(overrides or {})
        for material in self.materials:
            if material in ("IN718", "SS316"):
                continue
            inputs = self.inputs(material)
            for section, fields in {
                "lattice": ("density_kg_per_m3", "N_L_mol_per_m3", "D0_m2_per_s", "E_L_kJ_mol"),
                "boundary_trap": ("Eb_kJ_mol", "Gamma_sites_per_m2"),
                "dislocation_trap": ("Eb_kJ_mol", "b_m"),
                "charging_fit": ("k", "m"),
            }.items():
                for field in fields:
                    inputs.setdefault(section, {}).setdefault(field, None)
            missing = []

            def placeholders(node, path=""):
                for key, val in node.items():
                    if key.startswith("_") or key in RUNTIME_KEYS:
                        continue
                    if key == "Gamma_sites_per_m2" and node.get("type") == "volume_trap":
                        continue  # volume trap: N_T comes from f_v, not from an interface area
                    full = f"{path}.{key}" if path else key
                    if isinstance(val, dict):
                        placeholders(val, full)
                    elif val is None and key != "i_unit":
                        node[key] = 0.0
                        missing.append(full)

            placeholders(inputs)
            inputs["_placeholder_paths"] = missing


def load_parameters(overrides=None):
    return AppParameterDB(overrides)


# Default inputs per (material, condition). "src" says where each number comes from.
DEFAULTS = {
    ("IN718", "wrought"): dict(ppm=150.0, T_C=90.0, length_um=6.2, rho_d=1e12, src=dict(
        ppm="measured plateau, wrought (JSON validation_data, 5 mA/cm², 90 °C)",
        T_C="validation charging temperature (JSON)", length_um="grain size (JSON microstructure_reference)",
        rho_d="not used: dislocations are part of TDS trap 2 for IN718")),
    ("IN718", "AM_random_average"): dict(ppm=200.0, T_C=90.0, length_um=0.55, rho_d=1e15, src=dict(
        ppm="measured plateau, AM (JSON validation_data, 5 mA/cm², 90 °C)",
        T_C="validation charging temperature (JSON)", length_um="cell spacing (JSON microstructure_reference)",
        rho_d="not used: dislocations are part of TDS trap 2 for IN718")),
    ("SS316", "wrought"): dict(ppm=30.0, T_C=90.0, length_um=34.0, rho_d=1e12, src=dict(
        ppm="chosen so the charging law gives a lab-scale current (~25 mA/cm²); no SS316 validation data",
        T_C="same as the IN718 reference set-up",
        length_um="own measurement, 316L after 1200 °C HT, 200× (l̄ = 34.5 µm; not validated)",
        rho_d="typical annealed austenite (assumption)")),
    ("SS316", "AM"): dict(ppm=30.0, T_C=90.0, length_um=15.0, rho_d=1e15, src=dict(
        ppm="chosen so the charging law gives a lab-scale current (~25 mA/cm²); no SS316 validation data",
        T_C="same as the IN718 reference set-up",
        length_um="typical LPBF 316L high-angle grain size (assumption; not measured)",
        rho_d="typical LPBF 316L incl. cell walls (assumption)")),
    ("linepipe_steel", "default"): dict(ppm=1.0, T_C=25.0, length_um=5.5, rho_d=3e14, src=dict(
        ppm="typical cathodic charging level for X65 ferrite (~75 mA/cm² with the JSON charging law)",
        T_C="inside the stated D0/E_L validity range (-40 to 80 °C, flag F17)",
        length_um="own measurement, l̄ 4.8–6.1 µm (validated vs X70 4.7–6.8 µm)",
        rho_d="TEM, as-received X65–X80: 2.2–5.8e14 m⁻² (Tovee PhD thesis, Birmingham)")),
}


def defaults_for(material, condition):
    """Default app inputs for this material/condition (falls back to the material's first entry)."""
    if (material, condition) in DEFAULTS:
        return DEFAULTS[(material, condition)]
    for (mat, _), val in DEFAULTS.items():
        if mat == material:
            return val
    return dict(ppm=0.0, T_C=25.0, length_um=0.0, rho_d=0.0, src={})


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
    d = defaults_for(material, condition)
    return float(d["length_um"]), float(d["rho_d"])


def prepared_db(db, material, condition):
    """Copy of the DB with the condition's lattice values applied and k converted to A/m² (solver units)."""
    if db.inputs(material).get("_placeholder_paths"):
        raise ValueError(f"{material} is a placeholder; material parameters are incomplete")
    db = deepcopy(db)
    inputs = db.inputs(material)
    for key, val in inputs["lattice"].get("per_condition", {}).get(condition, {}).items():
        inputs["lattice"][key] = val
    fit = inputs["charging_fit"]
    k, m = db.get(material, "charging_fit.k"), db.get(material, "charging_fit.m")
    if fit.get("i_unit") == "mA/cm^2" and k is not None and m is not None:
        k = k / 10.0 ** m
    return db, k, m


PSEUDO_TRAP_NAMES = {"vacancy (coherent)": ("vacancies (equilibrium)", "vacancy"),
                     "ferrite_cementite_interface (coherent)": ("ferrite/cementite interface", "interface")}


def predict_with_parameters(material, condition, micro, cond, *, db, options=None, relative_density=None,
                            twin_fraction=None, cementite_Sv_m2_m3=None, **kwargs):
    """relative_density: SS316 AM run-time input (scales N_L, density and the wppm-based k).
    twin_fraction: SS316 f_twin_counted, S_v = (2/L)(1 - f) (JSON default 0).
    cementite_Sv_m2_m3: linepipe ferrite/cementite interface area per volume (0/None = not included)."""
    db, micro, options, k, m, notes = prepare_inputs(material, condition, micro, cond, db=db, options=options,
        relative_density=relative_density, twin_fraction=twin_fraction, cementite_Sv_m2_m3=cementite_Sv_m2_m3)
    kwargs.setdefault("k", k)
    kwargs.setdefault("m", m)
    result = hcp.predict(material, condition, micro, cond, db=db, options=options, **kwargs)
    for t in result.traps:
        if t["name"] in PSEUDO_TRAP_NAMES:
            t["name"], t["kind"] = PSEUDO_TRAP_NAMES[t["name"]]
            t["N_T_source"] = "JSON formula"
    result.warnings.extend(notes)
    return result


def prepare_inputs(material, condition, micro, cond, *, db, options=None, relative_density=None,
                   twin_fraction=None, cementite_Sv_m2_m3=None):
    """Apply every JSON rule; returns (db, micro, options, k, m, notes) ready for the solver."""
    db, k, m = prepared_db(db, material, condition)
    inputs = db.inputs(material)
    rd = relative_density
    if rd is not None and condition in inputs.get("relative_density_runtime", []):
        if not 0 < rd <= 1:
            raise ValueError("Relative density must be between 0 and 1")
        inputs["lattice"]["N_L_mol_per_m3"] *= rd
        inputs["lattice"]["density_kg_per_m3"] *= rd
        k *= rd        # k was converted from wppm with the fully dense density
    micro = deepcopy(micro)
    f_twin = inputs.get("twin_fraction_counted", 0) if twin_fraction is None else twin_fraction
    if "twin_fraction_counted" in inputs and condition == "wrought" and f_twin and \
            micro.boundary_Sv_m2_per_m3 is None and micro.boundary_length_scale_m:
        if not 0 <= f_twin < 1:
            raise ValueError("Twin fraction must be between 0 and 1")
        micro.boundary_Sv_m2_per_m3 = 2.0 / micro.boundary_length_scale_m * (1 - f_twin)
    options = deepcopy(options or hcp.TrapOptions())
    # extra JSON traps, passed to the unchanged solver as fixed-area "coherent" populations
    if options.density_mode != "tds_fit":
        vac = inputs.get("vacancy_trap")
        if vac:
            N_sites = inputs["lattice"]["N_L_mol_per_m3"] * hcp.N_A    # 1 octahedral site per atom
            nt = vac["n_H_per_vacancy"] * N_sites * np.exp(-vac["Q_v_kJ_mol"] * 1e3 / (hcp.R * cond.T_K))
            inputs.setdefault("precipitate_traps", {})["vacancy"] = {
                "always_coherent": True, "coherent": {"Eb_kJ_mol": vac["Eb_kJ_mol"], "Gamma_sites_per_m2": nt}}
            micro.precipitates.append(hcp.PrecipitatePopulation("vacancy", Sv_coherent=1.0))
        fc = inputs.get("interface_traps", {}).get("ferrite_cementite")
        if fc and cementite_Sv_m2_m3:
            inputs.setdefault("precipitate_traps", {})["ferrite_cementite_interface"] = {
                "always_coherent": True, "coherent": dict(fc)}
            micro.precipitates.append(hcp.PrecipitatePopulation("ferrite_cementite_interface",
                                                                Sv_coherent=float(cementite_Sv_m2_m3)))
    volume_notes = _volume_trap_populations(db, material, micro)
    if inputs.get("dislocation_trap", {}).get("separate_trap") is False:
        micro.dislocation_density_m2 = None
    for pop in micro.precipitates:
        if db.get(material, f"precipitate_traps.{pop.phase}.always_coherent", False):
            pop.coherency_limit_m = float("inf")
            if pop.diameters_m is None:
                pop.Sv_coherent = (pop.Sv_coherent or 0.0) + (pop.Sv_incoherent or 0.0)
                pop.Sv_incoherent = 0.0
    if options.include_shallow_trap is None and db.get(material, "shallow_trap_tds.include_in_microstructure"):
        options.include_shallow_trap = True
    return db, micro, options, k, m, volume_notes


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
