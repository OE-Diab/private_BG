# SPDX-License-Identifier: MIT
import tempfile
import unittest
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import jax.numpy as jnp
from health_twin_privacy.patient_exports import load_patient_exports, is_patient_export, COLUMNS
from health_twin_privacy.physiology import fphys

class PatientExportsTests(unittest.TestCase):
    def test_adapter_and_invalid_window(self):
        n = 8640
        a = np.column_stack((np.arange(n), np.full(n, 100.), np.full(n, 10.), np.full(n, 20.), np.full(n, 100.)))
        a[25, 1] = -1
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'data.zip'
            with zipfile.ZipFile(path, 'w') as z:
                z.writestr('csv_files/Patient_0.csv', pd.DataFrame(a, columns=COLUMNS).to_csv(index=False))
            with self.assertRaises(ValueError):
                load_patient_exports(path, sample_minutes=2)
            self.assertTrue(is_patient_export(path))
            clients, audit = load_patient_exports(path)
            c = clients[0]
            self.assertEqual(c.id, 'Patient_0')
            self.assertEqual(audit[0]['sample_minutes'], 5)
            self.assertEqual(c.train['u'].shape[1:], (144, 4))
            self.assertEqual(audit[0]['splits']['train']['excluded_nonpositive'], 1)
            self.assertTrue((c.train['y'] > 0).all())
            np.testing.assert_array_equal(c.train['rates'][0, 0], [1, 2, 1])
            np.testing.assert_array_equal(c.train['signs'][0], [1, 1, -1])
            self.assertLessEqual(c.train['start_min'][-1] + 720, c.val['start_min'][0])
            self.assertLessEqual(c.val['start_min'][-1] + 720, c.test['start_min'][0])

    def test_profile_signs(self):
        p = jnp.array([100., 4., 10., 10., 30.])
        for i, expected in enumerate([1, 1, -1]):
            r = jnp.eye(3)[i][None, :]
            g = float(fphys(r, 100., p, jnp.array([1., 1., -1.]))[0])
            self.assertGreater((g - 100) * expected, 0)
