"""Validate manual size bins and convert counts/fractions to model populations."""
import math

import pandas as pd

import H_charging_predict as hcp
import tem_bridge as tb


def populations_from_rows(rows, phases, method, area_um2=0, foil_nm=0):
    populations, report = [], []
    for index, row in enumerate(rows, 1):
        def number(key):
            val = row.get(key, 0)
            val = 0.0 if val is None else float(val)
            if not math.isfinite(val) or val < 0:
                raise ValueError(f"Row {index}: {key} must be a finite, nonnegative number")
            return val

        count = number("Count") if method == "Counts" else 0
        fv_pct = number("Volume fraction (%)") if method == "Volume fraction" else 0
        if count == 0 and fv_pct == 0:
            continue
        phase = row.get("Phase")
        if phase not in phases:
            raise ValueError(f"Row {index}: select a phase defined for this material")
        shape = "sphere" if phase == "gamma_prime" else "disc"
        diameter = number("Diameter (nm)")
        thickness = number("Thickness (nm)") if shape == "disc" else 0.0
        if diameter <= 0 or (shape == "disc" and thickness <= 0):
            raise ValueError(f"Row {index}: enter a positive diameter and, for discs, thickness")
        if method == "Counts":
            if count != int(count):
                raise ValueError(f"Row {index}: count must be a whole number")
            if not math.isfinite(area_um2) or not math.isfinite(foil_nm) or min(area_um2, foil_nm) <= 0:
                raise ValueError("Counts require a positive examined area and TEM foil thickness")
            group = pd.DataFrame({"diameter_nm": [diameter], "thickness_nm": [thickness]})
            fv, _ = tb.volume_fraction(group, shape, int(count), area_um2, foil_nm)
        else:
            fv = fv_pct / 100
        if not 0 < fv <= 1:
            raise ValueError(f"Row {index}: estimated volume fraction must be between 0 and 100%")
        populations.append(hcp.PrecipitatePopulation(phase, volume_fraction=fv,
            diameters_m=[diameter * 1e-9],
            thicknesses_m=[thickness * 1e-9] if shape == "disc" else None, shape=shape))
        report.append({"Phase": phase, "Shape": shape, "Diameter (nm)": diameter,
                       "Thickness (nm)": thickness if shape == "disc" else None,
                       "Count": int(count) if method == "Counts" else None, "Volume fraction (%)": fv * 100})
    if not populations:
        raise ValueError("Enter at least one precipitate row with a positive count or volume fraction")
    if sum(p.volume_fraction for p in populations) > 1 + 1e-12:
        raise ValueError("Combined precipitate volume fractions cannot exceed 100%")
    return populations, report
