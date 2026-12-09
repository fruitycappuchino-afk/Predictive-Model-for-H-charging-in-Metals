"""Check the supplied model/JSON connection and zero-only placeholders."""
import unittest

import numpy as np

import H_charging_predict as hcp
from app_parameters import (DEFAULTS, boundary_kind, has_tds_traps, load_parameters, microstructure_defaults,
                            predict_with_parameters)


class ParameterImportTests(unittest.TestCase):
    def setUp(self):
        self.db = load_parameters()

    def test_reference_values_and_unit_conversion(self):
        for condition, nl, relative_density in (("wrought", 142500, 1),
                ("AM_parallel_BD", 142200, .998), ("AM_perpendicular_BD", 142100, .997),
                ("AM_random_average", 142200, .9975)):
            result = predict_with_parameters("IN718", condition, hcp.Microstructure(),
                hcp.ChargingConditions(363.15, .0005, 150), db=self.db,
                options=hcp.TrapOptions(density_mode="tds_fit"), solve_time=False)
            self.assertAlmostEqual(result.i_mA_cm2, (result.C_L_required_mol_m3 / 2.88) ** (1 / 1.032))
            self.assertAlmostEqual(result.theta_L, result.C_L_required_mol_m3 / nl)
            self.assertAlmostEqual(result.C_target_mol_m3, 150e-6 * 8190 * relative_density / hcp.M_H)

    def test_precipitates_and_shallow_trap_follow_reference(self):
        micro = hcp.Microstructure(boundary_length_scale_m=.55e-6, dislocation_density_m2=1e14,
            precipitates=[hcp.PrecipitatePopulation("gamma_double_prime", volume_fraction=.03,
                diameters_m=[100e-9], thicknesses_m=[10e-9]),
                hcp.PrecipitatePopulation("gamma_prime", Sv_incoherent=1e6)])
        result = predict_with_parameters("IN718", "AM_random_average", micro,
            hcp.ChargingConditions(363.15, .0005, 150), db=self.db, solve_time=False)
        self.assertEqual([t["kind"] for t in result.traps], ["boundary", "tds_shallow", "precipitate", "precipitate"])
        self.assertEqual([t["Eb_kJ_mol"] for t in result.traps[-2:]], [7.3, 6.97])
        self.assertTrue(all("(coherent)" in t["name"] for t in result.traps[-2:]))
        self.assertEqual(micro.dislocation_density_m2, 1e14)  # adapter doesn't mutate caller data

    def test_all_three_materials_complete_and_run_with_defaults(self):
        for (material, condition), d in DEFAULTS.items():
            self.assertFalse(self.db.inputs(material).get("_placeholder_paths"))
            mode = "tds_fit" if has_tds_traps(self.db, material, condition) else "microstructure"
            result = predict_with_parameters(material, condition,
                hcp.Microstructure(boundary_length_scale_m=d["length_um"] * 1e-6, dislocation_density_m2=d["rho_d"]),
                hcp.ChargingConditions(d["T_C"] + 273.15, .0005, d["ppm"]), db=self.db,
                options=hcp.TrapOptions(density_mode=mode), solve_time=False)
            self.assertGreater(result.i_mA_cm2, 0)
        self.assertEqual(self.db.get("linepipe_steel", "lattice.density_kg_per_m3"), 7870)
        self.assertEqual(self.db.get("linepipe_steel", "charging_fit.k"), 1.011)
        self.assertEqual(self.db.get("linepipe_steel", "charging_fit.m"), .472)
        self.assertEqual(boundary_kind(self.db, "SS316", "AM"), "grain")       # cell walls -> rho_d, not S_v
        self.assertEqual(boundary_kind(self.db, "IN718", "AM_random_average"), "cell")

    def test_incoherent_carbide_is_a_volume_trap(self):
        pop = hcp.PrecipitatePopulation("carbide", volume_fraction=5e-4, diameters_m=[3.4e-9, 5.5e-9],
                                        thicknesses_m=[1.1e-9, 1.5e-9])
        result = predict_with_parameters("linepipe_steel", "default",
            hcp.Microstructure(boundary_length_scale_m=5.5e-6, dislocation_density_m2=3e14, precipitates=[pop]),
            hcp.ChargingConditions(298.15, .0005, 1), db=self.db, solve_time=False)
        traps = {t["name"]: t for t in result.traps}
        v = np.pi * np.array([1.7e-9, 2.75e-9]) ** 2 * np.array([1.1e-9, 1.5e-9])
        f_inc = 5e-4 * v[1] / v.sum()                                      # only the 5.5 nm disc is > 4.2 nm
        self.assertAlmostEqual(traps["carbide (incoherent)"]["N_T_mol_m3"], 7.1e25 * 100 * f_inc / hcp.N_A)
        self.assertEqual(traps["carbide (incoherent)"]["Eb_kJ_mol"], 53)
        self.assertIn("carbide (coherent)", traps)
        self.assertIsNotNone(pop.diameters_m)                               # caller data not mutated

    def test_extra_json_traps_and_inputs(self):
        C = hcp.ChargingConditions(363.15, .0005, 30)
        micro = hcp.Microstructure(boundary_length_scale_m=34e-6, dislocation_density_m2=1e12)
        base = predict_with_parameters("SS316", "wrought", micro, C, db=self.db, solve_time=False)
        twin = predict_with_parameters("SS316", "wrought", micro, C, db=self.db, solve_time=False, twin_fraction=.4)
        gb = lambda r: [t for t in r.traps if t["kind"] == "boundary"][0]["N_T_mol_m3"]
        self.assertAlmostEqual(gb(twin) / gb(base), .6)                     # S_v = (2/L)(1 - f)
        vac = [t for t in base.traps if t["kind"] == "vacancy"][0]
        self.assertAlmostEqual(vac["N_T_mol_m3"], 143000 * np.exp(-180.91e3 / (hcp.R * 363.15)))
        self.assertEqual(vac["Eb_kJ_mol"], 37.63)
        am = hcp.Microstructure(boundary_length_scale_m=15e-6, dislocation_density_m2=1e15)
        dense = predict_with_parameters("SS316", "AM", am, C, db=self.db, solve_time=False)
        porous = predict_with_parameters("SS316", "AM", am, C, db=self.db, solve_time=False, relative_density=.98)
        self.assertAlmostEqual(porous.C_target_mol_m3 / dense.C_target_mol_m3, .98)
        lp = predict_with_parameters("linepipe_steel", "default",
            hcp.Microstructure(boundary_length_scale_m=5.5e-6, dislocation_density_m2=3e14),
            hcp.ChargingConditions(298.15, .0005, 1), db=self.db, solve_time=False, cementite_Sv_m2_m3=1e6)
        fc = [t for t in lp.traps if t["kind"] == "interface"][0]
        self.assertAlmostEqual(fc["N_T_mol_m3"], 1e6 * 5.96e19 / hcp.N_A)
        self.assertEqual(fc["Eb_kJ_mol"], 10.85)

    def test_validation_helpers(self):
        import validation as val
        self.assertEqual(val.temperature_range_C(self.db, "linepipe_steel"), [-40, 80])
        self.assertIsNone(val.temperature_range_C(self.db, "IN718"))
        self.assertIn("F17", [f for f, _ in val.json_flags(self.db, "linepipe_steel")])
        self.assertNotIn("F13", [f for f, _ in val.json_flags(self.db, "IN718")])   # only on unused entries
        meas = val.measured_uptake(self.db, "IN718", "AM_random_average")
        self.assertEqual(sorted(meas["series"]), ["AM_parallel_BD", "AM_perpendicular_BD"])
        ppm, plateau, _ = val.uptake_curve("IN718", "wrought", hcp.Microstructure(), db=self.db,
            options=hcp.TrapOptions(density_mode="tds_fit"), i_mA_cm2=5, T_K=363.15, thickness_m=.5e-3,
            faces=2, days=[1, 4, 14, 60])
        self.assertTrue(np.all(np.diff(ppm) > 0) and abs(ppm[-1] / plateau - 1) < 1e-3)

    def test_override_still_wins(self):
        db = load_parameters({"lattice.N_L_mol_per_m3": 123456})
        result = predict_with_parameters("IN718", "AM_random_average", hcp.Microstructure(),
            hcp.ChargingConditions(363.15, .0005, 150), db=db,
            options=hcp.TrapOptions(density_mode="tds_fit"), solve_time=False)
        self.assertAlmostEqual(result.theta_L, result.C_L_required_mol_m3 / 123456)


if __name__ == "__main__":
    unittest.main()
