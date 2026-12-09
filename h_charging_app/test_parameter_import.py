"""Check the supplied model/JSON connection and zero-only placeholders."""
import unittest

import numpy as np

import H_charging_predict as hcp
from app_parameters import (boundary_kind, defaults_for, load_parameters, microstructure_defaults,
                            predict_with_parameters)


class ParameterImportTests(unittest.TestCase):
    def setUp(self):
        self.db = load_parameters()

    def test_reference_values_and_unit_conversion(self):
        for condition, nl, relative_density in (("wrought", 142500, 1),
                ("AM_parallel_BD", 142200, .998), ("AM_perpendicular_BD", 142100, .997),
                ("AM_random_average", 142200, .9975)):
            result = predict_with_parameters("IN718", condition, hcp.Microstructure(boundary_length_scale_m=10e-6),
                hcp.ChargingConditions(363.15, .0005, 150), db=self.db, solve_time=False)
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
        self.assertEqual([t["kind"] for t in result.traps],
                         ["boundary", "dislocation", "precipitate", "precipitate"])
        self.assertEqual([t["Eb_kJ_mol"] for t in result.traps[-2:]], [7.3, 6.97])
        self.assertTrue(all("(coherent)" in t["name"] for t in result.traps[-2:]))
        self.assertEqual(micro.dislocation_density_m2, 1e14)  # adapter doesn't mutate caller data

    def test_defaults_come_from_json_only(self):
        self.assertEqual(defaults_for("IN718", "wrought"), {"T_C": 25.0, "ppm": 50.0})
        self.assertEqual(microstructure_defaults(self.db, "IN718", "wrought"), (6.2, 0.0))
        self.assertEqual(microstructure_defaults(self.db, "IN718", "AM_random_average"), (13.9, 0.0))
        self.assertEqual(microstructure_defaults(self.db, "linepipe_steel", "as_received"), (5.45, 0.0))  # own SEM measurement
        for material, condition in (("SS316", "wrought"), ("SS316", "AM"), ("linepipe_steel", "as_received")):
            if material == "SS316":
                self.assertEqual(microstructure_defaults(self.db, material, condition),
                                 ((25.0 if condition == "wrought" else 15.5), 0.0))   # Alvarez et al. 2023
            result = predict_with_parameters(material, condition, hcp.Microstructure(boundary_length_scale_m=10e-6),
                hcp.ChargingConditions(298.15, .0005, 50), db=self.db, solve_time=False)
            self.assertGreater(result.i_mA_cm2, 0)
        self.assertEqual(self.db.get("linepipe_steel", "lattice.density_kg_per_m3"), 7870)
        self.assertIsNone(self.db.get("linepipe_steel", "dislocation_trap.rho_d_m-2.value"))  # no 0 placeholders
        self.assertEqual(boundary_kind(self.db, "SS316", "AM"), "grain")
        self.assertEqual(boundary_kind(self.db, "IN718", "AM_random_average"), "grain")

    def test_in718_grain_boundary_and_dislocation_traps(self):
        """GB: N_T = 2*Gamma/(L*N_A), Eb 30.7; dislocations (incl. AM cell walls): N_T = rho_d/(b*N_A), Eb 27.1."""
        L, rho_d = 6.2e-6, 1e14
        for condition in ("wrought", "AM_random_average"):
            result = predict_with_parameters("IN718", condition,
                hcp.Microstructure(boundary_length_scale_m=L, dislocation_density_m2=rho_d),
                hcp.ChargingConditions(298.15, .0005, 50), db=self.db, solve_time=False)
            traps = {t["kind"]: t for t in result.traps}
            self.assertAlmostEqual(traps["boundary"]["N_T_mol_m3"], 2 * 1.47e19 / (L * hcp.N_A))
            self.assertEqual(traps["boundary"]["Eb_kJ_mol"], 30.7)
            self.assertAlmostEqual(traps["dislocation"]["N_T_mol_m3"], rho_d / (2.545e-10 * hcp.N_A))
            self.assertEqual(traps["dislocation"]["Eb_kJ_mol"], 27.1)
        result = predict_with_parameters("IN718", "wrought", hcp.Microstructure(boundary_length_scale_m=L),
            hcp.ChargingConditions(298.15, .0005, 50), db=self.db, solve_time=False)
        self.assertNotIn("dislocation", [t["kind"] for t in result.traps])     # rho_d = 0 -> trap off

    def test_bubble_check_uses_own_measurements(self):
        from app_parameters import bubble_check
        b = bubble_check(self.db, 162.2, 324.3)                 # 0.3 A on the 1.85 cm² dog-bone
        self.assertAlmostEqual(b["visible"]["2g_thiourea"], 0.1728, places=3)
        self.assertAlmostEqual(b["visible"]["4g_thiourea"], 0.1271, places=3)
        self.assertAlmostEqual(b["h2_mol_s"], 0.3243 / (2 * 96485.33212), places=9)
        self.assertEqual(b["status"], "above_onset")
        self.assertEqual(bubble_check(self.db, 100, 200)["status"], "ok")
        self.assertEqual(bubble_check(self.db, 1660, 3320)["status"], "beyond_range")
        self.assertIsNone(bubble_check(self.db, 5, 10)["visible"]["2g_thiourea"])
        self.assertEqual(bubble_check(self.db, 5, 10)["status"], "below_range")

    def test_pct_maximum(self):
        from app_parameters import pct_maximum
        cond = hcp.ChargingConditions(298.15, .0005, 1.0)
        for material, condition, x, sites in (("IN718", "wrought", .01, 1), ("SS316", "wrought", .19, 1),
                                              ("linepipe_steel", "as_received", .001, 6)):
            m = pct_maximum(self.db, material, condition, hcp.Microstructure(boundary_length_scale_m=10e-6), cond)
            N_L = self.db.get(material, "lattice.N_L_mol_per_m3")
            rho = self.db.get(material, "lattice.density_kg_per_m3")
            self.assertAlmostEqual(m["lattice_wppm"], x * N_L / sites * hcp.M_H / rho * 1e6, delta=1e-6 * m["lattice_wppm"] + 1e-9)
            self.assertGreaterEqual(m["total_wppm"], m["lattice_wppm"])

    def test_practical_maximum(self):
        from app_parameters import practical_maximum
        self.assertEqual([practical_maximum(self.db, m)["wppm"] for m in ("IN718", "SS316", "linepipe_steel")],
                         [30.0, 100.0, 3.0])

    def test_incoherent_carbide_is_a_volume_trap(self):
        pop = hcp.PrecipitatePopulation("carbide", volume_fraction=5e-4, diameters_m=[3.4e-9, 5.5e-9],
                                        thicknesses_m=[1.1e-9, 1.5e-9])
        result = predict_with_parameters("linepipe_steel", "as_received",
            hcp.Microstructure(boundary_length_scale_m=5.5e-6, dislocation_density_m2=3e14, precipitates=[pop]),
            hcp.ChargingConditions(298.15, .0005, 1), db=self.db, solve_time=False)
        traps = {t["name"]: t for t in result.traps}
        v = np.pi * np.array([1.7e-9, 2.75e-9]) ** 2 * np.array([1.1e-9, 1.5e-9])
        f_inc = 5e-4 * v[1] / v.sum()                                      # only the 5.5 nm disc is > 4.2 nm
        self.assertAlmostEqual(traps["carbide (incoherent)"]["N_T_mol_m3"], 7.1e25 * 100 * f_inc / hcp.N_A)
        self.assertEqual(traps["carbide (incoherent)"]["Eb_kJ_mol"], 53)
        self.assertIn("carbide (coherent)", traps)
        self.assertIsNotNone(pop.diameters_m)                               # caller data not mutated

    def test_override_still_wins(self):
        db = load_parameters({"lattice.N_L_mol_per_m3": 123456})
        result = predict_with_parameters("IN718", "AM_random_average", hcp.Microstructure(boundary_length_scale_m=10e-6),
            hcp.ChargingConditions(363.15, .0005, 150), db=db, solve_time=False)
        self.assertAlmostEqual(result.theta_L, result.C_L_required_mol_m3 / 123456)


if __name__ == "__main__":
    unittest.main()
