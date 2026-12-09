"""
Quick start:   python H_charging_predict.py --selftest | --missing IN718 | --demo
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.sparse import diags

R = 8.314462618        # J/(mol K)
N_A = 6.02214076e23    # 1/mol
M_H = 1.008e-3         # kg/mol

DEFAULT_JSON = Path(__file__).with_name("hydrogen_trap_parameters.json")

# standard atomic masses, g/mol (for composition -> N_L)
ATOMIC_MASS = {"Ni": 58.693, "Cr": 51.996, "Fe": 55.845, "Nb": 92.906, "Mo": 95.95, "Ti": 47.867, "Al": 26.982,
               "Co": 58.933, "Mn": 54.938, "Cu": 63.546, "Si": 28.086, "C": 12.011, "V": 50.942, "W": 183.84,
               "N": 14.007, "S": 32.06, "P": 30.974, "B": 10.81, "Ta": 180.948, "Zr": 91.224}

# =============================================================================
# Errors
# =============================================================================
class MissingInputError(RuntimeError):
    """Raised when required data is null in the JSON and was not overridden. Lists every missing item."""
    def __init__(self, items: Sequence[str]):
        self.items = list(items)
        super().__init__("Missing input(s):\n  - " + "\n  - ".join(self.items) +
                         "\nFill them in the JSON (materials.<name>.model_inputs) or pass overrides={...}.")

class _Need:
    def __init__(self):
        self.items: List[str] = []

    def raise_if_any(self):
        if self.items:
            raise MissingInputError(self.items)

# =============================================================================
# Data containers (will come from GUI)
# =============================================================================
@dataclass
class Material:
    name: str
    N_L: float                    # interstitial lattice sites, mol/m^3
    density: float                # kg/m^3 (for wppm <-> mol/m^3)
    D0: Optional[float]           # LATTICE pre-exponential diffusivity, m^2/s  (None -> time step skipped)
    E_L: Optional[float]          # lattice diffusion activation energy, J/mol

@dataclass
class Trap:
    name: str
    dH: float                     # binding energy, J/mol (NEGATIVE)
    N_T: float                    # trap site density, mol/m^3
    kind: str = ""                # boundary | dislocation | precipitate | tds_shallow
    source: str = ""              # how N_T was obtained

@dataclass
class ChargingConditions:
    """External / fixed parameters from the slide."""
    T_K: float
    thickness_m: float
    ppm_target: float                 # final total H concentration, wppm
    roughness_factor: float = 1.0     # real area / geometric area (>= 1)
    faces_charged: int = 2            # 2 = both faces, 1 = one face (other face no-flux)
    uniformity: float = 0.95          # centre must reach this fraction of the target

def sv_from_intercept_length(L_m: float) -> float:
    """S_v = 2 / mean intercept length  (grain size or cell spacing), m^2/m^3."""
    return 2.0 / L_m

def sv_from_boundary_length_per_area(L_A_m_per_m2: float) -> float:
    """S_v = (4/pi) * L_A : boundary length per unit area on a 2-D section (EBSD/SEM map)."""
    return 4.0 / np.pi * L_A_m_per_m2

def sv_from_grain_surface_areas(total_grain_surface_area_m2: float, volume_m3: float) -> float:
    """If you SUM the surface area of every grain, each boundary is counted twice -> halve it."""
    return 0.5 * total_grain_surface_area_m2 / volume_m3

@dataclass
class PrecipitatePopulation:
    """One precipitate phase. Give EITHER Option A OR Option B (see module docstring)."""
    phase: str                                   # key in JSON precipitate_traps, e.g. "gamma_double_prime"
    # Option A: areas already split by coherency (m^2/m^3)
    Sv_coherent: Optional[float] = None
    Sv_incoherent: Optional[float] = None
    # Option B: raw particle data
    volume_fraction: Optional[float] = None      # total f_v of this phase
    diameters_m: Optional[Sequence[float]] = None  # per particle, broad-face diameter 2r
    thicknesses_m: Optional[Sequence[float]] = None  # per particle (discs only)
    shape: str = "disc"                          # "disc" (pi r^2 h) | "sphere"
    area_mode: str = "full"                      # discs: "full" = faces+rim, "broad_faces" = 2 pi r^2 only
    coherency_limit_m: Optional[float] = None    # overrides the JSON limit
    assume_if_no_limit: Optional[str] = None     # "coherent" | "incoherent" when no limit exists

    def split_Sv(self, json_limit_m: Optional[float]) -> Tuple[float, float, Optional[str]]:
        """Return (Sv_coherent, Sv_incoherent, note)."""
        if self.diameters_m is None:
            return (self.Sv_coherent or 0.0), (self.Sv_incoherent or 0.0), None
        if self.volume_fraction is None:
            raise ValueError(f"{self.phase}: volume_fraction is required with per-particle data")
        d = np.asarray(self.diameters_m, float)
        if self.shape == "disc":
            if self.thicknesses_m is None:
                raise ValueError(f"{self.phase}: thicknesses_m is required for discs")
            h = np.asarray(self.thicknesses_m, float)
            r = d / 2
            V = np.pi * r**2 * h
            A = 2 * np.pi * r**2 + (2 * np.pi * r * h if self.area_mode == "full" else 0.0)
        elif self.shape == "sphere":
            V = np.pi * d**3 / 6
            A = np.pi * d**2
        else:
            raise ValueError("shape must be 'disc' or 'sphere'")
        limit = self.coherency_limit_m if self.coherency_limit_m is not None else json_limit_m
        note = None
        if limit is None:
            if self.assume_if_no_limit not in ("coherent", "incoherent"):
                raise MissingInputError([f"coherency_limits_nm.{self.phase}  (or set assume_if_no_limit on the population)"])
            coh = np.full(d.shape, self.assume_if_no_limit == "coherent")
            note = f"{self.phase}: no coherency limit; all particles treated as {self.assume_if_no_limit}"
        else:
            coh = d <= limit                       # coherency is lost ABOVE the limit
        V_all = V.sum()
        return (self.volume_fraction * A[coh].sum() / V_all,
                self.volume_fraction * A[~coh].sum() / V_all, note)

@dataclass
class Microstructure:
    """Everything the SEM/TEM codes must supply."""
    boundary_Sv_m2_per_m3: Optional[float] = None
    boundary_length_scale_m: Optional[float] = None   # grain size (wrought/steels) or cell spacing (AM IN718)
    dislocation_density_m2: Optional[float] = None
    precipitates: List[PrecipitatePopulation] = field(default_factory=list)

    def boundary_Sv(self) -> Optional[float]:
        if self.boundary_Sv_m2_per_m3 is not None:
            return self.boundary_Sv_m2_per_m3
        if self.boundary_length_scale_m is not None:
            return sv_from_intercept_length(self.boundary_length_scale_m)
        return None

@dataclass
class TrapOptions:
    density_mode: str = "microstructure"       # "microstructure" (S_v*Gamma) | "tds_fit" (N_T from the paper's TDS fit)
    include_shallow_trap: Optional[bool] = None  # None -> True in tds_fit mode, False in microstructure mode (flag F04)
    use_slide_candidates_for_coherent: bool = False  # substitute unverified slide Eb for the COHERENT class
    range_policy: Optional[str] = None         # None | "low" | "mid" | "high": pick Eb from a slide range
    on_missing: str = "error"                  # "error" | "skip" (skip a trap whose data is missing; warns)

# =============================================================================
# Parameter database (JSON)
# =============================================================================
def molar_mass_from_wt_pct(comp: Dict[str, Optional[float]]) -> float:
    """Average molar mass (kg/mol) from wt%. One element may be None = balance."""
    comp = dict(comp)
    nones = [k for k, v in comp.items() if v is None]
    if len(nones) > 1:
        raise ValueError("at most one balance element (None) allowed")
    if nones:
        comp[nones[0]] = 100.0 - sum(v for v in comp.values() if v is not None)
    tot = sum(comp.values())
    moles = sum(w / ATOMIC_MASS[el] for el, w in comp.items())
    return tot / moles / 1000.0

class ParameterDB:
    """Reads materials.<name>.model_inputs from the JSON. `overrides` win over the file.
    Override keys are dotted paths, e.g. {"lattice.D0_m2_per_s": 6.4e-7,
                                          "precipitate_traps.gamma_double_prime.coherent.Gamma_sites_per_m2": 1e19}
    Prefix with the material ("IN718.lattice.D0_m2_per_s") to apply to one material only."""

    def __init__(self, path: Path | str = DEFAULT_JSON, overrides: Optional[dict] = None):
        self.path = Path(path)
        with open(self.path, encoding="utf-8") as f:
            self.data = json.load(f)
        if self.data.get("_meta", {}).get("schema_version", 1) < 2:
            raise ValueError("JSON schema_version >= 2 required (needs materials.<name>.model_inputs)")
        self.overrides = dict(overrides or {})

    @property
    def materials(self) -> List[str]:
        return list(self.data["materials"].keys())

    def inputs(self, material: str) -> dict:
        try:
            return self.data["materials"][material]["model_inputs"]
        except KeyError:
            raise KeyError(f"material '{material}' not in JSON; available: {self.materials}")

    def get(self, material: str, path: str, default=None):
        for key in (f"{material}.{path}", path):
            if key in self.overrides:
                return self.overrides[key]
        node = self.inputs(material)
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def coherency_limit_m(self, material: str, phase: str) -> Optional[float]:
        v = self.get(material, f"coherency_limits_nm.{phase}")
        return None if v is None else v * 1e-9

    def missing(self, material: str) -> List[str]:
        """Every null leaf in model_inputs (ignores optional 'slide_candidate_*' keys)."""
        out: List[str] = []

        def walk(node, prefix):
            if isinstance(node, dict):
                for k, v in node.items():
                    if not k.startswith("_") and not k.startswith("slide_candidate"):
                        walk(v, f"{prefix}.{k}" if prefix else k)
            elif node is None and f"{material}.{prefix}" not in self.overrides and prefix not in self.overrides:
                out.append(prefix)
        walk(self.inputs(material), "")
        return out

# =============================================================================
# Build Material and traps from JSON + microstructure
# =============================================================================
def build_material(db: ParameterDB, material: str, need: _Need, density_kg_m3: Optional[float] = None,
                   composition_wt_pct: Optional[dict] = None, M_avg_kg_mol: Optional[float] = None) -> Material:
    sites = db.get(material, "lattice.sites_per_atom")
    N_L = db.get(material, "lattice.N_L_mol_per_m3")
    rho = density_kg_m3 if density_kg_m3 is not None else db.get(material, "lattice.density_kg_per_m3")
    if rho is None:
        need.items.append("lattice.density_kg_per_m3  (or pass density_kg_m3=...)")
    if N_L is None:
        M = M_avg_kg_mol if M_avg_kg_mol is not None else (
            molar_mass_from_wt_pct(composition_wt_pct) if composition_wt_pct else None)
        if rho is None or M is None or sites is None:
            need.items.append("lattice.N_L_mol_per_m3  (or pass density_kg_m3 and composition_wt_pct / M_avg_kg_mol)")
        else:
            N_L = sites * rho / M
    D0 = db.get(material, "lattice.D0_m2_per_s")
    E_L = db.get(material, "lattice.E_L_kJ_mol")
    return Material(material, N_L, rho, D0, None if E_L is None else E_L * 1e3)


def _cond_base(db, material, key, condition):
    pc = db.get(material, f"{key}.per_condition")
    if isinstance(pc, dict):
        if condition not in pc:
            raise KeyError(f"condition '{condition}' not defined for {material}.{key}; options: {list(pc)}")
        return f"{key}.per_condition.{condition}"
    return key

def _pick_Eb(db, material, base, opts: TrapOptions, notes: List[str]) -> Optional[float]:
    Eb = db.get(material, f"{base}.Eb_kJ_mol")
    if Eb is not None:
        return float(Eb)
    if opts.use_slide_candidates_for_coherent and base.endswith(".coherent"):
        c = db.get(material, f"{base}.slide_candidate_Eb_kJ_mol")
        if isinstance(c, (int, float)):
            notes.append(f"{base}: using slide candidate Eb = {c} kJ/mol (coherency of the slide value NOT confirmed)")
            return float(c)
    if opts.range_policy:
        rng = db.get(material, f"{base}.Eb_range_kJ_mol")
        if rng:
            lo, hi = rng
            v = {"low": lo, "mid": (lo + hi) / 2, "high": hi}[opts.range_policy]
            notes.append(f"{base}: Eb = {v} kJ/mol chosen by range_policy='{opts.range_policy}' from slide range {rng}")
            return float(v)
    return None

def build_traps(db: ParameterDB, material: str, condition: str, micro: Microstructure,
                need: _Need, opts: TrapOptions) -> Tuple[List[Trap], List[str]]:
    traps: List[Trap] = []
    notes: List[str] = []

    def commit(label: str, local: List[str], trap: Optional[Trap]):
        if local:
            if opts.on_missing == "skip":
                notes.append(f"SKIPPED {label}: missing " + ", ".join(local))
            else:
                need.items.extend(local)
        elif trap is not None:
            traps.append(trap)

    shallow = opts.include_shallow_trap if opts.include_shallow_trap is not None else (opts.density_mode == "tds_fit")

    # ---- boundary trap
    base = _cond_base(db, material, "boundary_trap", condition)
    local: List[str] = []
    Eb = _pick_Eb(db, material, base, opts, notes)
    if Eb is None:
        local.append(f"{base}.Eb_kJ_mol")
    trap = None
    if opts.density_mode == "tds_fit":
        nt = db.get(material, f"{base}.N_T_tds_per_m3")
        if nt is None:
            local.append(f"{base}.N_T_tds_per_m3")
        elif Eb is not None:
            trap = Trap(f"boundary ({condition})", -Eb * 1e3, nt / N_A, "boundary", "TDS fit")
    else:
        Sv = micro.boundary_Sv()
        G = db.get(material, "boundary_trap.Gamma_sites_per_m2")
        if Sv is None:
            local.append("Microstructure.boundary_Sv_m2_per_m3 or boundary_length_scale_m")
        if G is None:
            local.append("boundary_trap.Gamma_sites_per_m2")
        if not local:
            trap = Trap(f"boundary ({condition})", -Eb * 1e3, Sv * G / N_A, "boundary", "S_v x Gamma")
    commit("boundary trap", local, trap)

    # ---- shallow TDS trap (optional)
    if shallow:
        base = _cond_base(db, material, "shallow_trap_tds", condition)
        Eb1, nt1 = db.get(material, f"{base}.Eb_kJ_mol"), db.get(material, f"{base}.N_T_tds_per_m3")
        local = [f"{base}.{k}" for k, v in (("Eb_kJ_mol", Eb1), ("N_T_tds_per_m3", nt1)) if v is None]
        commit("shallow TDS trap", local,
               None if local else Trap("shallow TDS trap 1", -Eb1 * 1e3, nt1 / N_A, "tds_shallow", "TDS fit"))
        if not local:
            notes.append("Shallow TDS Trap 1 included: do not also treat these sites as the lattice (flag F04).")

    if opts.density_mode == "tds_fit":
        return traps, notes          # TDS-fit mode = the paper's two-trap system only

    # ---- dislocations
    rho_d = micro.dislocation_density_m2
    if rho_d is not None and rho_d > 0:
        local = []
        Eb = _pick_Eb(db, material, "dislocation_trap", opts, notes)
        b = db.get(material, "dislocation_trap.b_m")
        if Eb is None:
            local.append("dislocation_trap.Eb_kJ_mol")
        if b is None:
            local.append("dislocation_trap.b_m")
        commit("dislocation trap", local,
               None if local else Trap("dislocations", -Eb * 1e3, rho_d / b / N_A, "dislocation", "rho_d / b"))
    else:
        notes.append("No dislocation density given: dislocation trap not included.")

    # ---- precipitates (coherent / incoherent classes)
    for pop in micro.precipitates:
        if db.get(material, f"precipitate_traps.{pop.phase}") is None:
            need.items.append(f"precipitate_traps.{pop.phase}  (phase not defined for {material} in the JSON)")
            continue
        try:
            Sv_c, Sv_i, note = pop.split_Sv(db.coherency_limit_m(material, pop.phase))
        except MissingInputError as e:
            need.items.extend(e.items)
            continue
        if note:
            notes.append(note)
        for cls, Sv in (("coherent", Sv_c), ("incoherent", Sv_i)):
            if not Sv:
                continue
            base = f"precipitate_traps.{pop.phase}.{cls}"
            local = []
            Eb = _pick_Eb(db, material, base, opts, notes)
            G = db.get(material, f"{base}.Gamma_sites_per_m2")
            if Eb is None:
                local.append(f"{base}.Eb_kJ_mol")
            if G is None:
                local.append(f"{base}.Gamma_sites_per_m2")
            commit(f"{pop.phase} ({cls})", local,
                   None if local else Trap(f"{pop.phase} ({cls})", -Eb * 1e3, Sv * G / N_A, "precipitate", "S_v x Gamma"))
    return traps, notes

# =============================================================================
# Thermodynamics (Oriani)
# =============================================================================
def D_lattice(mat: Material, T):
    return mat.D0 * np.exp(-mat.E_L / (R * T))


def _theta(C_L, mat: Material):
    return np.clip(np.asarray(C_L, float) / mat.N_L, 0.0, 1.0 - 1e-12)


def trapped_conc(C_L, mat: Material, traps: Sequence[Trap], T):
    """Total trapped H: sum_i N_T,i K_i th / (1 + (K_i - 1) th)."""
    th = _theta(C_L, mat)
    total = 0.0
    for t in traps:
        K = np.exp(-t.dH / (R * T))
        total = total + t.N_T * K * th / (1.0 + (K - 1.0) * th)
    return total


def total_conc(C_L, mat, traps, T):
    return np.asarray(C_L, float) + trapped_conc(C_L, mat, traps, T)


def dCT_dCL(C_L, mat: Material, traps: Sequence[Trap], T):
    """sum_i dC_T,i/dC_L = sum_i (N_T,i/N_L) K_i / (1 + (K_i - 1) th)^2."""
    th = _theta(C_L, mat)
    s = 0.0
    for t in traps:
        K = np.exp(-t.dH / (R * T))
        s = s + (t.N_T / mat.N_L) * K / (1.0 + (K - 1.0) * th) ** 2
    return s


def D_eff(C_L, mat, traps, T):
    return D_lattice(mat, T) / (1.0 + dCT_dCL(C_L, mat, traps, T))


def ppm_to_mol_m3(ppm_wt: float, mat: Material) -> float:
    return ppm_wt * 1e-6 * mat.density / M_H


def mol_m3_to_ppm(C: float, mat: Material) -> float:
    return C * M_H / mat.density * 1e6


def required_lattice_conc(C_target, mat, traps, T) -> float:
    """Solve C_target = C_L + sum C_T,i for C_L."""
    f = lambda CL: float(total_conc(CL, mat, traps, T)) - C_target
    hi = 0.999 * mat.N_L
    if f(hi) < 0:
        raise ValueError("Target concentration is above what the lattice can hold (check N_L, ppm, density).")
    return brentq(f, 1e-14, hi, xtol=1e-14, rtol=1e-12)

# =============================================================================
# Step C: current density   C_L = k * i_real^m
# =============================================================================
def current_density(C_L: float, k: float, m: float, roughness: float = 1.0) -> float:
    """Geometric current density (A/m^2) needed for lattice concentration C_L."""
    return roughness * (C_L / k) ** (1.0 / m)


def lattice_conc_from_current(i_geom: float, k: float, m: float, roughness: float = 1.0) -> float:
    return k * (i_geom / roughness) ** m


def ppm_at_current_density(i_geom_A_m2: float, mat: Material, traps, T, k: float, m: float,
                           roughness: float = 1.0) -> float:
    """Forward use / validation: H content (wppm) reached at saturation for a given current density."""
    C_L = lattice_conc_from_current(i_geom_A_m2, k, m, roughness)
    return mol_m3_to_ppm(float(total_conc(C_L, mat, traps, T)), mat)


def fit_k_m(i_geom_A_m2: Sequence[float], ppm_saturation: Sequence[float], mat: Material, traps,
            T: float, roughness: float = 1.0) -> Tuple[float, float, float]:
    """Fit C_L = k i^m from (current density, saturated wppm) pairs. Needs >= 2 distinct current densities.
    Returns (k, m, R^2 of the log-log fit)."""
    i = np.asarray(i_geom_A_m2, float) / roughness
    C_L = np.array([required_lattice_conc(ppm_to_mol_m3(p, mat), mat, traps, T) for p in ppm_saturation])
    x, y = np.log(i), np.log(C_L)
    m, lnk = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - (m * x + lnk)) ** 2) / np.sum((y - y.mean()) ** 2)
    return float(np.exp(lnk)), float(m), float(r2)


# =============================================================================
# Step D: charging time (1-D slab)
#   dC_L/dt = D_eff(C_L) d2C_L/dx2     with D_eff = D_L / (1 + sum dC_T/dC_L)
# =============================================================================
def charging_time(C_surface, C_target, mat, traps, T, thickness, uniformity=0.95,
                  faces_charged=2, n=80, t_max=1e10) -> float:
    """Time until the CENTRE (or far face if one-sided) total concentration reaches uniformity*C_target."""
    length = thickness / 2 if faces_charged == 2 else thickness
    dx = length / (n - 1)

    def rhs(t, C):
        Cb = C.copy()
        Cb[-1] = C_surface
        lap = np.empty_like(Cb)
        lap[1:-1] = (Cb[2:] - 2 * Cb[1:-1] + Cb[:-2]) / dx**2
        lap[0] = 2 * (Cb[1] - Cb[0]) / dx**2     # symmetry / no-flux at x = 0
        lap[-1] = 0.0
        return D_eff(Cb, mat, traps, T) * lap

    def hit(t, C):
        return float(total_conc(C[0], mat, traps, T)) - uniformity * C_target
    hit.terminal, hit.direction = True, 1

    C0 = np.full(n, 1e-9)
    C0[-1] = C_surface
    sol = solve_ivp(rhs, (0, t_max), C0, method="BDF", events=hit, rtol=1e-6, atol=1e-10,
                    jac_sparsity=diags([np.ones(n - 1), np.ones(n), np.ones(n - 1)], [-1, 0, 1]))
    return float(sol.t_events[0][0]) if sol.t_events[0].size else float("inf")

# =============================================================================
# Result + single entry point for the GUI
# =============================================================================
@dataclass
class Result:
    material: str
    condition: str
    C_target_mol_m3: float
    C_L_required_mol_m3: float
    theta_L: float
    i_A_m2: Optional[float]
    time_s: Optional[float]
    D_L_m2_s: Optional[float]
    D_eff_m2_s: Optional[float]
    traps: List[dict]
    warnings: List[str]

    @property
    def i_mA_cm2(self):
        return None if self.i_A_m2 is None else self.i_A_m2 / 10.0

    @property
    def time_h(self):
        return None if self.time_s is None else self.time_s / 3600.0

    @property
    def time_days(self):
        return None if self.time_s is None else self.time_s / 86400.0

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d.update(i_mA_cm2=self.i_mA_cm2, time_h=self.time_h, time_days=self.time_days)
        return {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in d.items()}

    def summary(self) -> str:
        f = lambda v, fmt: "n/a" if v is None else format(v, fmt)
        lines = [f"{self.material} / {self.condition}",
                 f"  target H            : {self.C_target_mol_m3:.4g} mol/m^3",
                 f"  required C_L        : {self.C_L_required_mol_m3:.4g} mol/m^3  (theta_L = {self.theta_L:.3g})",
                 f"  current density     : {f(self.i_mA_cm2, '.4g')} mA/cm^2   ({f(self.i_A_m2, '.4g')} A/m^2)",
                 f"  charging time       : {f(self.time_h, '.4g')} h   ({f(self.time_days, '.4g')} days)",
                 f"  D_L / D_eff         : {f(self.D_L_m2_s, '.3g')} / {f(self.D_eff_m2_s, '.3g')} m^2/s",
                 "  traps:"]
        for t in self.traps:
            lines.append(f"    {t['name']:<34} Eb={t['Eb_kJ_mol']:>6.2f} kJ/mol  N_T={t['N_T_mol_m3']:.3g} mol/m^3  "
                         f"theta_T={t['theta_T']:.3g}  share of H={t['share_of_total_H']*100:.1f}%")
        for w in self.warnings:
            lines.append(f"  ! {w}")
        return "\n".join(lines)

def predict(material: str, condition: str, micro: Microstructure, cond: ChargingConditions, *,
            db: Optional[ParameterDB] = None, density_kg_m3: Optional[float] = None,
            composition_wt_pct: Optional[dict] = None, M_avg_kg_mol: Optional[float] = None,
            options: Optional[TrapOptions] = None, k: Optional[float] = None, m: Optional[float] = None,
            solve_time: bool = True) -> Result:
    db = db or ParameterDB()
    opts = options or TrapOptions()
    need = _Need()
    mat = build_material(db, material, need, density_kg_m3, composition_wt_pct, M_avg_kg_mol)
    traps, notes = build_traps(db, material, condition, micro, need, opts)
    need.raise_if_any()
    T = cond.T_K

    C_t = ppm_to_mol_m3(cond.ppm_target, mat)
    C_L = required_lattice_conc(C_t, mat, traps, T)
    th = float(_theta(C_L, mat))
    warns = list(notes)
    if not traps:
        warns.append("No traps in the model: D_eff = D_L and all H is lattice H.")

    # diagnostics per trap
    tot = float(total_conc(C_L, mat, traps, T))
    diag = []
    for t in traps:
        K = float(np.exp(-t.dH / (R * T)))
        th_T = K * th / (1 + (K - 1) * th)
        diag.append(dict(name=t.name, kind=t.kind, Eb_kJ_mol=-t.dH / 1e3, N_T_mol_m3=t.N_T, K=K, theta_T=th_T,
                         C_T_mol_m3=t.N_T * th_T, share_of_total_H=t.N_T * th_T / tot, N_T_source=t.source))

    # C: current density
    k = k if k is not None else db.get(material, "charging_fit.k")
    m = m if m is not None else db.get(material, "charging_fit.m")
    i = None
    if k is None or m is None:
        warns.append("Current density NOT computed: charging_fit.k / m missing (fit with fit_k_m()).")
    else:
        i = current_density(C_L, k, m, cond.roughness_factor)

    # D: charging time
    t_s = D_L = D_e = None
    if mat.D0 is None or mat.E_L is None:
        warns.append("Charging time NOT computed: lattice D0 / E_L missing.")
    else:
        D_L = float(D_lattice(mat, T))
        D_e = float(D_eff(C_L, mat, traps, T))
        if solve_time:
            t_s = charging_time(C_L, C_t, mat, traps, T, cond.thickness_m, cond.uniformity, cond.faces_charged)
            if not np.isfinite(t_s):
                warns.append("Target not reached within t_max (1e10 s).")
    return Result(material, condition, C_t, C_L, th, i, t_s, D_L, D_e, diag, warns)

# =============================================================================
# Self-test, demo, CLI
# =============================================================================
def selftest() -> None:
    mat = Material("toy", N_L=1.5e5, density=8190.0, D0=6.4e-7, E_L=40.2e3)
    traps = [Trap("a", -27e3, 2e-1 * 100), Trap("b", -12e3, 5.0)]
    T = 298.15
    # 1. Oriani inverse
    Ct = ppm_to_mol_m3(10, mat)
    CL = required_lattice_conc(Ct, mat, traps, T)
    assert abs(float(total_conc(CL, mat, traps, T)) - Ct) / Ct < 1e-9
    # 2. analytic dC_T/dC_L vs numerical derivative
    h = CL * 1e-5
    num = (trapped_conc(CL + h, mat, traps, T) - trapped_conc(CL - h, mat, traps, T)) / (2 * h)
    assert abs(float(num) - float(dCT_dCL(CL, mat, traps, T))) / float(num) < 1e-5
    # 3. coherent/incoherent split partitions the total area
    d = np.array([10e-9, 20e-9, 30e-9, 40e-9]); h_ = d / 2.5
    pop = PrecipitatePopulation("x", volume_fraction=0.1, diameters_m=d, thicknesses_m=h_)
    c, i_, _ = pop.split_Sv(25e-9)
    all_ = PrecipitatePopulation("x", volume_fraction=0.1, diameters_m=d, thicknesses_m=h_,
                                 coherency_limit_m=1.0).split_Sv(None)[0]
    assert abs(c + i_ - all_) / all_ < 1e-12 and c > 0 and i_ > 0
    # 4. fit_k_m recovers known k, m
    k0, m0 = 2.0, 0.43
    i_data = np.array([5, 20, 50, 200.0])
    ppm = [ppm_at_current_density(x, mat, traps, T, k0, m0) for x in i_data]
    kf, mf, r2 = fit_k_m(i_data, ppm, mat, traps, T)
    assert abs(kf - k0) / k0 < 1e-6 and abs(mf - m0) < 1e-6
    # 5. current density <-> C_L round trip, roughness
    assert abs(lattice_conc_from_current(current_density(3.0, 2.0, 0.43, 2.5), 2.0, 0.43, 2.5) - 3.0) < 1e-12
    # 6. time scales ~ L^2
    t1 = charging_time(CL, Ct, mat, traps, T, 0.5e-3)
    t2 = charging_time(CL, Ct, mat, traps, T, 1.0e-3)
    assert 3.5 < t2 / t1 < 4.5, (t1, t2)
    # 7. composition -> molar mass (IN718-like nominal)
    M = molar_mass_from_wt_pct({"Ni": 52.5, "Cr": 19, "Fe": None, "Nb": 5.1, "Mo": 3, "Ti": 0.9, "Al": 0.5})
    assert 0.057 < M < 0.060
    print("selftest passed (7 checks)")

def demo(json_path: Path | str = DEFAULT_JSON) -> Result:
    """ILLUSTRATIVE ONLY, NOT VALIDATED. Placeholder values are passed as overrides, never written to the JSON.
    Replace the Microstructure(...) numbers with the SEM/TEM outputs."""
    placeholders = {                                   # numbers taken from the original script's example
        "lattice.D0_m2_per_s": 6.4e-7,
        "charging_fit.k": 200.0,       # placeholder, chosen only so the demo current density is in a plausible range
        "boundary_trap.Gamma_sites_per_m2": 1e19,
        "dislocation_trap.Eb_kJ_mol": 20.0,
        "precipitate_traps.gamma_double_prime.coherent.Gamma_sites_per_m2": 1e19,
    }
    db = ParameterDB(json_path, overrides=placeholders)
    micro = Microstructure(
        boundary_length_scale_m=6.2e-6,                # <- SEM code: mean intercept length (wrought grain size)
        dislocation_density_m2=1e14,                   # <- external parameter
        precipitates=[PrecipitatePopulation(           # <- TEM code: per-particle sizes (all below 25 nm -> coherent)
            "gamma_double_prime", volume_fraction=0.12,
            diameters_m=[16e-9, 18e-9, 20e-9], thicknesses_m=[6e-9, 7.2e-9, 8e-9])])
    cond = ChargingConditions(T_K=363.15, thickness_m=0.5e-3, ppm_target=150, roughness_factor=1.0)
    res = predict("IN718", "wrought", micro, cond, db=db,
                  composition_wt_pct={"Ni": 52.5, "Cr": 19, "Fe": None, "Nb": 5.1, "Mo": 3, "Ti": 0.9, "Al": 0.5},
                  density_kg_m3=8190.0,
                  options=TrapOptions(use_slide_candidates_for_coherent=True))
    print(res.summary())
    return res

def _cli():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--json", default=str(DEFAULT_JSON))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--missing", metavar="MATERIAL", help="list every null input for a material")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    if a.demo:
        demo(a.json)
    if a.missing:
        items = ParameterDB(a.json).missing(a.missing)
        print(f"{len(items)} missing input(s) for {a.missing}:")
        for it in items:
            print("  -", it)
    if not (a.selftest or a.demo or a.missing):
        ap.print_help()

if __name__ == "__main__":
    _cli()