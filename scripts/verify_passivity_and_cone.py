"""Check the sector map, frozen certificate, and limits of time varying operation."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if not __debug__:
    raise RuntimeError("Verification requires Python assertions")

import argparse
import math

import numpy as np

from src.config import config
from src.mlpc.controller import square_to_sector_half_disk, sector_half_disk_to_square
from src.mlpc.passivity import (verify_frozen_sector_dissipativity,
                                run_adversarial_20ms_switching_counterexample)


def check_map(angle):
    rng = np.random.default_rng(17)
    boundary = [(x, y) for x in np.linspace(-1., 1., 401) for y in (-1., 1.)]
    points = boundary + [(y, x) for x, y in boundary] + [(0., 0.), (-1., 0.)]
    points.extend(rng.uniform(-1., 1., size=(4096, 2)))
    for x, y in points:
        a, b = square_to_sector_half_disk(x, y, angle)
        assert math.hypot(a, b) <= 1 + 1e-12
        assert abs(math.degrees(math.atan2(b, a))) <= angle + 1e-10
        xx, yy = sector_half_disk_to_square(a, b, angle)
        assert max(abs(xx-x), abs(yy-y)) < 1e-7
    for rad, theta in rng.uniform([0., -angle], [1., angle], size=(2048, 2)):
        u, v = rad * math.cos(math.radians(theta)), rad * math.sin(math.radians(theta))
        inv = sector_half_disk_to_square(u, v, angle)
        assert math.dist(square_to_sector_half_disk(*inv, angle), (u, v)) < 1e-7
    assert square_to_sector_half_disk(-1., 0., angle) == (0., 0.)
    assert sector_half_disk_to_square(0., 0., angle) == (-1., 0.)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k-em-N-per-A", "--k-em-n-per-a", dest="gain", type=float, default=1.)
    gain = parser.parse_args().gain
    c = config("controller")
    assert c["delta_max_deg"] == 65 and c["omega_band"] == [.91, 2.77]
    check_map(c["delta_max_deg"])
    cert = verify_frozen_sector_dissipativity(
        c["delta_max_deg"], *c["omega_band"], n_grid=20001, dt_s=c["dt_inner_s"],
        omega_ref_rad_s=2 * math.pi / c["T_p_nom_s"], tau_fast_s=c["tau_fast_s"],
        tau_slow_s=c["tau_slow_s"], tau_cur_s=c["tau_cur_s"])
    assert cert["A_strictly_positive"] and cert["min_Re_Ze_on_cone"] > 0
    assert cert["min_Re_Ze_at_90deg"] < 0 and round(cert["delta_crit_deg"], 1) == 74.9
    cases = run_adversarial_20ms_switching_counterexample(k_em_N_per_A=gain)
    threshold = cases["critical_bangbang_angle_deg"]
    assert round(threshold, 1) == 57.5 and abs(math.tan(math.radians(threshold)) - math.pi/2) < 1e-12
    assert cases["fixed_P_abs_W"] > 0 > cases["continuous_quadrant_W"]
    assert cases["amplitude_phase_20ms_W"] < cases["phase_20ms_W"] < 0
    assert math.isclose(cases["phase_20ms_W"], cases["continuous_quadrant_W"], rel_tol=.01)
    print("D_65 inverse and bounds OK. Frozen limit 74.9 deg. Switching threshold 57.5 deg.")
    print("Switching tests:", cases)


if __name__ == "__main__":
    main()
