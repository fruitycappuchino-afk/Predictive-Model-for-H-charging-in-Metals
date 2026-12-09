"""Adapt the reference parameter JSON without changing its values or source notes."""
from copy import deepcopy


def value(node):
    return node.get("value") if isinstance(node, dict) else node


def normalize(data):
    if data.get("_meta", {}).get("schema_version", 1) >= 2:
        return data
    if not isinstance(data.get("materials", {}).get("IN718", {}).get("tds_fitted_traps"), dict):
        raise ValueError("Unsupported parameter JSON: expected schema v2 or the reference trap parameter format")
    data = deepcopy(data)
    for name, material in data["materials"].items():
        lattice = material.get("lattice", {})
        charging = material.get("charging_law", {})
        inputs = {
            "lattice": {
                "D0_m2_per_s": value(lattice.get("D0_lattice_m2_per_s")),
                "E_L_kJ_mol": value(lattice.get("E_L_kJ_mol")),
                "N_L_mol_per_m3": value(lattice.get("N_L_mol_per_m3")),
                "density_kg_per_m3": None,
            },
            "charging_fit": {"k": value(charging.get("k")), "m": value(charging.get("m")),
                             "i_unit": charging.get("i_unit")},
        }
        if name == "IN718":
            # Density and porosity are explicitly recorded in the reference file.
            nl = lattice["N_L_mol_per_m3"]
            rho = nl["cross_check_rho_over_M"]["rho_wrought_kg_per_m3"]
            inputs["lattice"].update(
                density_kg_per_m3=rho,
                per_condition={c: {"N_L_mol_per_m3": case["N_L_mol_per_m3"],
                                   "density_kg_per_m3": rho * case["relative_density"]}
                               for c, case in nl["per_case"].items()})
            precip = material["precipitate_traps"]
            boundary = precip["boundary_and_dislocation_traps"]
            # Grain boundaries: N_T = 2*Gamma/(L*N_A) from the SEM grain size (wrought and AM), Eb from the JSON.
            gb = boundary["grain_boundary"]
            inputs["boundary_trap"] = {"Eb_kJ_mol": gb["Eb_kJ_mol"], "Gamma_sites_per_m2": gb["Gamma_sites_per_m2"]}
            # Shallow trap 1 stays the TDS-fitted volumetric trap.
            use_trap1 = material["tds_fitted_traps"].get("trap_1_description", {}).get("use_in_model", True)
            inputs["shallow_trap_tds"] = {"include_in_microstructure": bool(use_trap1), "per_condition": {
                condition: {"Eb_kJ_mol": traps["trap_1"]["Eb_kJ_mol"],
                            "N_T_tds_per_m3": traps["trap_1"]["N_T_per_m3"]}
                for condition, traps in material["tds_fitted_traps"]["conditions"].items()}}
            inputs["dislocation_trap"] = deepcopy(boundary["dislocation"])
            inputs["precipitate_traps"] = {
                phase: {"always_coherent": True,
                        "coherent": deepcopy(precip[phase]["interface_coherent"])}
                for phase in ("gamma_double_prime", "gamma_prime")}
        elif name == "SS316":
            traps = material["traps"]
            gb = traps.get("grain_boundary") or material.get("interface_and_dislocation_traps", {}).get(
                "grain_boundary", {})
            dis = traps.get("dislocation") or material.get("interface_and_dislocation_traps", {}).get(
                "dislocation", {})
            nl = value(lattice.get("N_L_mol_per_m3"))
            rho = nl.get("rho_kg_per_m3") if isinstance(nl, dict) else 8000.0
            inputs["lattice"].update(
                density_kg_per_m3=rho,
                N_L_mol_per_m3=value(lattice.get("N_L_mol_per_m3")),
                per_condition={
                    condition: {"D0_m2_per_s": entry["D0_m2_per_s"],
                               "E_L_kJ_mol": entry["E_L_kJ_mol"],
                               "N_L_mol_per_m3": 143000.0,
                               "density_kg_per_m3": rho}
                    for condition, entry in lattice.get("D_L_by_condition", {}).items()})
            inputs["boundary_trap"] = deepcopy(gb)
            inputs["dislocation_trap"] = deepcopy(dis)
            law = charging
            factor = rho * 1e-6 / 1.008e-3  # wppm -> mol/m^3
            inputs["charging_fit"] = {"k": value(law.get("k")) * factor,
                                      "m": value(law.get("m")), "i_unit": law.get("i_unit")}
            inputs["shallow_trap_tds"] = {"include_in_microstructure": False}
        elif name == "linepipe_steel":
            nl = lattice.get("N_L_mol_per_m3")
            if isinstance(nl, dict) and nl.get("rho_kg_per_m3") is not None:
                # Density is already recorded with N_L (rho = 7870 kg/m^3 for ferrite).
                inputs["lattice"]["density_kg_per_m3"] = float(nl["rho_kg_per_m3"])
            if "interface_and_dislocation_traps" in material:
                traps = material["interface_and_dislocation_traps"]
                inputs["boundary_trap"] = deepcopy(traps["grain_boundary_ferrite_ferrite"])
                inputs["dislocation_trap"] = deepcopy(material.get("dislocation", {}))
            else:
                ranges = material["traps_slide_ranges"]
                for key, source in (("boundary_trap", "grain_boundary_ferrite_ferrite"),
                                    ("dislocation_trap", "dislocation_elastic_strain_field")):
                    inputs[key] = {"Eb_kJ_mol": ranges[source]["Eb_kJ_mol_selected"],
                                   "Eb_range_kJ_mol": ranges[source]["Eb_range_kJ_mol"]}
            carbide = material["carbide_traps_for_pipeline"]
            inputs["precipitate_traps"] = {"carbide": {
                cls: deepcopy(carbide[cls]) for cls in ("coherent", "incoherent")}}
            inputs["coherency_limits_nm"] = {"carbide": value(carbide["coherency_limit_nm"])}
        material["model_inputs"] = inputs
    data["_meta"]["schema_version"] = 2
    return data
