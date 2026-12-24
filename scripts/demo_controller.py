"""Synthetic telemetry and a generic illustrative drive, not the authors' identified WEC."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if not __debug__:
    raise RuntimeError("Verification requires Python assertions")

import argparse
import math

import numpy as np
import torch

from src.config import config, load_plant
from src.mlpc.controller import EnvelopeGatedMLPC
from src.observations import ObservationHistory
from src.safety.supervisor import ElectricalSnapshot, OneStepSafetySupervisor, drive_params
from verify_checkpoints import load_actor


def demo(plant):
    torch.set_num_threads(1)
    actor = load_actor("mlpc_sac_deployed")
    c = config("controller")
    p = drive_params(plant, c)
    control = EnvelopeGatedMLPC(c)
    history = ObservationHistory()
    safety = OneStepSafetySupervisor(p, c["dt_inner_s"])
    hold = round(c["dt_outer_s"] / c["dt_inner_s"])
    previous, peak = 0., 0.
    start = (history.length - 1) * history.stride
    for tick in range(start + 20):
        t = tick * c["dt_inner_s"]
        z = 0.12 * math.sin(control.omega_ref * t)
        v = 0.12 * control.omega_ref * math.cos(control.omega_ref * t)
        rotor = -v / safety.h_lead
        e1, e2, radius, gate = control.update_coordinates(z)
        measured = previous * p.i_max_A
        snapshot = ElectricalSnapshot(0., rotor, 0., measured, p.v_bat_V)
        history.append([z, v, -v/3, measured, 0., rotor, previous, p.v_bat_V,
                        0., 1., 0., 0., e1, e2, radius])
        free = safety.update_free_accel(v, 0.)
        if tick < start:
            continue
        if (tick - start) % hold == 0:
            frames = history.window()
            assert frames.shape == (91, 15) and np.isfinite(frames).all()
            action = actor.act(frames)
        request, i1, i2 = control.synthesize_current_A(*action, e1, e2, gate)
        assert abs(math.degrees(math.atan2(i2, i1))) <= c["delta_max_deg"] + 1e-10
        assert abs(request) <= math.hypot(i1, i2) + 1e-9 <= p.i_max_A + 1e-8
        command, status = safety.supervise(request, z, v, free, snapshot)
        assert abs(command) <= p.i_max_A and status != "fallback"
        previous = command / p.i_max_A
        check = safety.rollout_candidate(previous, z, v, free, snapshot)
        assert not check["hard_bad"] and check["crossings"] == 0
        peak = max(peak, abs(command))
    assert peak > 0
    print(f"Synthetic 91x15 | GRU | D_65 | 20 inner ticks | peak screened {peak:.3f} A")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plant-config")
    demo(load_plant(parser.parse_args().plant_config))
