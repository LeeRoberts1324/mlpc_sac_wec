"""Exercise the generic illustrative drive, not the authors' identified WEC."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if not __debug__:
    raise RuntimeError("Verification requires Python assertions")

import argparse

from src.config import config, load_plant
from src.safety.supervisor import (ElectricalSnapshot, OneStepSafetySupervisor, drive_params)


def exercise(plant):
    c = config("controller")
    s = OneStepSafetySupervisor(drive_params(plant, c), c["dt_inner_s"])
    p = s.p
    assert (p.warn_V, p.safe_V, c["rollout_substeps"]) == (.4, .5, 20)
    mid = (p.hard_lower_m + p.hard_upper_m) / 2
    rest = ElectricalSnapshot(0., 0., 0., 0., p.v_bat_V)
    assert s.update_free_accel(0, 0) == 0
    assert 0 < s.update_free_accel(1, 0) <= p.a_free_clip_mps2
    # Find a physical override fixture by scanning synchronous speeds.
    for velocity in [0.8] + [i * p.v_max_mps / 80 for i in range(1, 80)]:
        state = rest._replace(rotor_rad_s=-velocity / s.h_lead)
        fixture = (-p.i_max_A, mid, velocity, 0., state)
        if s.supervise(*fixture)[1] == "override":
            break
    else:
        raise AssertionError("No override at scanned speeds for this plant")
    for grid in [11, 41, 101]:
        for case, args in [
            ("pass", (0., mid, 0., 0., rest)),
            ("override", fixture),
            ("fallback", (0., p.hard_upper_m + 1., 0., 0., rest)),
        ]:
            iq, status = s.supervise(*args, dense_grid_points=grid)
            assert status == case and abs(iq) <= p.i_max_A
            result = s.rollout_candidate(iq / p.i_max_A, *args[1:], n_sub=20)
            assert result["hard_bad"] == (case == "fallback")
            if case == "override":
                assert iq != args[0]
        print(f"{grid} candidates: pass, override, fallback OK. Thresholds {p.warn_V}/{p.safe_V} V")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plant-config")
    exercise(load_plant(parser.parse_args().plant_config))
