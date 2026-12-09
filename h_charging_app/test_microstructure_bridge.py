"""End-to-end calibration and measurements using known synthetic dimensions."""
import io
import unittest

import numpy as np
from PIL import Image, TiffImagePlugin

from microstructure_bridge import run_measurement


def tiff_bytes(image):
    meta = TiffImagePlugin.ImageFileDirectory_v2()
    meta[34118] = "Image Pixel Size = 100 nm"
    stream = io.BytesIO()
    Image.fromarray(image.astype("uint8")).save(stream, format="TIFF", tiffinfo=meta)
    return stream.getvalue()


class MicrostructureTests(unittest.TestCase):
    def test_cell_spacing_with_automatic_metadata_calibration(self):
        _, x = np.indices((288, 288))
        image = 128 + 70 * np.cos(2 * np.pi * x / 20)
        result = run_measurement(tiff_bytes(image), "cells.tif", "IN718", "cell")
        self.assertTrue(result["ok"], result.get("error"))
        self.assertAlmostEqual(result["pixel_size_um"], .1)
        self.assertAlmostEqual(result["length_um"], 2.0, delta=.15)
        self.assertIn("Measurement overlay", result["images"])

    def test_grain_intercepts_with_automatic_calibration(self):
        y, x = np.indices((288, 288))
        image = np.where((x % 40 < 3) | (y % 40 < 3), 25, 200)
        result = run_measurement(tiff_bytes(image), "grains.tif", "IN718", "grain")
        self.assertTrue(result["ok"], result.get("error"))
        self.assertAlmostEqual(result["length_um"], 4.0, delta=.6)
        self.assertGreater(result["crossings"], 50)

    def test_missing_calibration_returns_failure(self):
        stream = io.BytesIO()
        Image.fromarray(np.full((128, 128), 128, dtype="uint8")).save(stream, format="PNG")
        result = run_measurement(stream.getvalue(), "uncalibrated.png", "IN718", "grain")
        self.assertFalse(result["ok"])


if __name__ == "__main__":
    unittest.main()
