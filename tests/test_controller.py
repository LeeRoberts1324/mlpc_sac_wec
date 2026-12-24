import math
import unittest

import numpy as np

from src.baselines.controllers import FixedMLPC, GainScheduledMLPC, GS_MAXP, LinearRC
from src.config import config, load_plant
from src.mlpc.controller import EnvelopeGatedMLPC, square_to_sector_half_disk, sector_half_disk_to_square
from src.mlpc.rice import RiceFrequencyEstimator
from src.mooring.models import from_plant
from src.observations import ObservationHistory


class ControllerTests(unittest.TestCase):
    def test_causal_staggered_rings(self):
        h = ObservationHistory()
        with self.assertRaises(ValueError):
            h.window()
        for tick in range(480):
            frame = [tick, 0, 0, 60, -60, 100, 0, 53, 0, 1, 0, 0, 0, 0, .5]
            h.append(dict(zip(h.order, frame)))
            if tick >= 450:
                np.testing.assert_array_equal(h.window()[:, 0], np.arange(tick-450, tick+1, 5))
        np.testing.assert_array_equal(h.window()[-1, [3,4,5,7,14]], [1,-1,1,1,1])
        h.reset()
        h.append(np.zeros(15))
        self.assertEqual(h.window().shape, (91, 15))
        self.assertFalse(h.window()[:, 0].any())

    def test_limits_and_reset(self):
        loop = EnvelopeGatedMLPC()
        self.assertEqual(loop.update_coordinates(.2), (0., 0., 0., 0.))
        for t in range(300):
            e1, e2, _, gate = loop.update_coordinates(math.sin(t / 30))
            iq, a, b = loop.synthesize_current_A(1, 1, e1, e2, gate)
            self.assertLessEqual(abs(iq), loop.i_max_A + 1e-9)
            self.assertAlmostEqual(math.hypot(a, b), loop.i_max_A)
        loop.reset()
        self.assertEqual(loop.update_coordinates(0)[-1], 0)

    def test_bijection(self):
        self.assertEqual(square_to_sector_half_disk(0, 0), (.5, 0.))
        for xy in [(-1, 0), (-1, -1), (1, 1), (0, -.25)]:
            np.testing.assert_allclose(sector_half_disk_to_square(*square_to_sector_half_disk(*xy)),
                                       xy, atol=1e-7)

    def test_mooring_continuity_and_slopes(self):
        for seabed in [True, False]:
            m = from_plant(load_plant(), seabed)
            transition = m.transition_distance_m
            y = m.vertical_force_N(transition)
            for dx, slope in [(-.01, m.slack_stiffness_Npm), (.01, m.taut_stiffness_Npm)]:
                self.assertAlmostEqual((y - m.vertical_force_N(transition + dx))/dx, slope, places=6)

    def test_baselines(self):
        self.assertEqual(LinearRC(2.).command_A(1.), config("controller")["i_max_A"])
        self.assertAlmostEqual(FixedMLPC().command_A(1., 0., 1.), 40*math.cos(math.radians(36)))
        gs = GainScheduledMLPC(dict(GS_MAXP, amp_base_A=-10.))
        gs.ms_vo = 0.
        gs.update_and_command_A(1, 0, .1, 1, 0, 0)
        self.assertAlmostEqual(math.hypot(gs.I1, gs.I2), 5.)
        rice = RiceFrequencyEstimator()
        rice.update(0., 0.)
        for _ in range(100):
            high = rice.update(0., 50.)
        self.assertEqual(high, 2.5)
