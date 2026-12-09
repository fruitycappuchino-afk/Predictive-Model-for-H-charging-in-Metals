import unittest

from manual_precipitates import populations_from_rows


class ManualPrecipitateTests(unittest.TestCase):
    phases = ["gamma_prime", "gamma_double_prime"]

    def test_counts_and_volume_fraction_agree(self):
        row = {"Phase": "gamma_double_prime", "Diameter (nm)": 20, "Thickness (nm)": 5, "Count": 100}
        counted, _ = populations_from_rows([row], self.phases, "Counts", 1, 100)
        direct, _ = populations_from_rows([{**row, "Volume fraction (%)": counted[0].volume_fraction * 100}],
                                        self.phases, "Volume fraction")
        self.assertAlmostEqual(counted[0].volume_fraction, direct[0].volume_fraction)
        double, _ = populations_from_rows([{**row, "Count": 200}], self.phases, "Counts", 1, 100)
        self.assertAlmostEqual(double[0].volume_fraction, 2 * counted[0].volume_fraction)
        self.assertEqual(direct[0].shape, "disc")

    def test_sphere_needs_no_particle_thickness_or_foil_in_fraction_mode(self):
        populations, _ = populations_from_rows([{"Phase": "gamma_prime", "Diameter (nm)": 20,
            "Thickness (nm)": None, "Volume fraction (%)": 2}], self.phases, "Volume fraction")
        self.assertEqual(populations[0].shape, "sphere")
        self.assertIsNone(populations[0].thicknesses_m)

    def test_incomplete_counts_and_invalid_fractions_are_rejected(self):
        row = {"Phase": "gamma_double_prime", "Diameter (nm)": 20, "Thickness (nm)": 5, "Count": 100}
        with self.assertRaisesRegex(ValueError, "examined area"):
            populations_from_rows([row], self.phases, "Counts")
        with self.assertRaisesRegex(ValueError, "Combined"):
            populations_from_rows([{**row, "Volume fraction (%)": 60}] * 2, self.phases, "Volume fraction")
        with self.assertRaisesRegex(ValueError, "whole number"):
            populations_from_rows([{**row, "Count": 1.5}], self.phases, "Counts", 1, 100)


if __name__ == "__main__":
    unittest.main()
