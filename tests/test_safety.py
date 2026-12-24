import unittest

from src.config import config, load_plant
from src.safety.supervisor import (DriveSafetyParams, ElectricalSnapshot, OneStepSafetySupervisor,
                                   drive_params)


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.p = drive_params(load_plant(), config("controller"))
        self.s = OneStepSafetySupervisor(self.p)
        self.e = ElectricalSnapshot(0., 0., 0., 0., self.p.v_bat_V)

    def test_injection_required(self):
        with self.assertRaises(TypeError):
            DriveSafetyParams()
        with self.assertRaises(TypeError):
            OneStepSafetySupervisor()

    def test_actual_rollouts(self):
        v = .8
        state = self.e._replace(rotor_rad_s=-v/self.s.h_lead)
        for grid in [0, 41, 101]:
            self.assertEqual(self.s.supervise(0., 0., 0., 0., self.e, grid), (0., "pass"))
            amp, status = self.s.supervise(-self.p.i_max_A, 0., v, 0., state, grid)
            self.assertEqual(status, "override")
            self.assertFalse(self.s.rollout_candidate(amp/self.p.i_max_A, 0., v, 0., state)["hard_bad"])
            self.assertEqual(self.s.supervise(0., self.p.hard_upper_m + 1., 0., 0., self.e, grid)[1],
                             "fallback")

    def test_inhibit(self):
        self.assertEqual(self.s.supervise(20., 0., 0., 0., self.e._replace(inhibited=True))[0], 0.)

    def test_four_level_order(self):
        def rollout(u, *args):
            # A faster but safe candidate beats an unsafe one. Speed then margin then distance.
            speed, margin = {0.: (0., .49), -.75: (4., 4.), -.5: (2., 1.),
                             .5: (2., 1.), .75: (2., .6)}.get(u, (5., .1))
            return dict(hard_bad=False, hard_margin=1., crossings=0,
                        rotor_end_rad_s=speed, min_planning_V=margin)
        self.s.rollout_candidate = rollout
        amp, status = self.s.supervise(12., 0., 0., 0., self.e)
        self.assertEqual((amp, status), (.5 * self.p.i_max_A, "override"))

    def test_warning_boundary(self):
        def rollout(u, *args):
            return dict(hard_bad=False, hard_margin=1., crossings=0,
                        rotor_end_rad_s=1., min_planning_V=.4)
        self.s.rollout_candidate = rollout
        self.assertEqual(self.s.supervise(12., 0., 0., 0., self.e)[1], "pass")
