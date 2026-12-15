import unittest

import numpy as np

from engines.wormhole.optics.spectrum import shift_vacuum


class SpectralTransferTest(unittest.TestCase):
    def test_shift_line_and_all_frequency_integral(self):
        nu = np.linspace(1e14, 9e14, 8001)
        line = np.maximum(1 - np.abs(nu - 4e14) / 2e13, 0)
        target = np.linspace(1e14, 18e14, 17001)
        spectra = shift_vacuum(nu, line, target, [1., 2.])
        self.assertTrue(np.allclose(target[np.argmax(spectra, axis=1)], [4e14, 8e14]))
        np.testing.assert_allclose(spectra.max(axis=1), [1., 8.])
        np.testing.assert_allclose(np.trapezoid(spectra, target, axis=1) /
                                   np.trapezoid(line, nu), [1., 16.])

    def test_invalid_shift_is_not_a_dark_ray(self):
        with self.assertRaises(ValueError):
            shift_vacuum([1., 2.], [1., 1.], [1.], 0.)


if __name__ == "__main__":
    unittest.main()
