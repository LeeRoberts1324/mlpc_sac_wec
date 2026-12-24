import unittest

import numpy as np
import pandas as pd

from src.evaluation import holm, nominal_tables, table


class StatisticsTests(unittest.TestCase):
    def test_balanced_panel_required(self):
        data = table("nominal_case_metrics")
        with self.assertRaises(AssertionError):
            nominal_tables(data.iloc[1:])
        with self.assertRaises(ValueError):
            nominal_tables(pd.concat([data, data.iloc[:1]]))

    def test_holm_monotonicity(self):
        np.testing.assert_allclose(holm([.2, .02, .01, .015]), [.2, .045, .04, .045])

    def test_invariance_to_case_order(self):
        tide, pairs = nominal_tables(table("nominal_case_metrics").iloc[::-1])
        self.assertEqual(len(tide), 42)
        self.assertEqual(len(pairs), 15)
        self.assertEqual(pairs.p_Holm.count(), 7)
        self.assertGreater(pairs.p_paired_t.min(), 0)
        self.assertLess(pairs.p_paired_t.min(), 1e-7)
        np.testing.assert_allclose(pairs.p_paired_t, table("paired_wave_statistics").p_paired_t)
