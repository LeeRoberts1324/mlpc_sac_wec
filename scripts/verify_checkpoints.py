"""Validate hashes, exact metadata, trainable sizes and deterministic inference."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if not __debug__:
    raise RuntimeError("Verification requires Python assertions")

import hashlib
import math

import numpy as np
import torch

from src.config import ROOT, config
from src.mlpc.controller import square_to_sector_half_disk
from src.rl.sac import Actor, Critic

CHECKPOINTS = ROOT / "checkpoints"
ROLES = {"mlpc_sac_deployed": (2, 75), "mlpc_sac_median": (2, 75),
         "dc_sac_constrained": (1, 60)}


def load_actor(role):
    dim, episode = ROLES[role]
    path = CHECKPOINTS / (role + ".pt")
    lines = (CHECKPOINTS / "checksums.sha256").read_text().splitlines()
    digests = {name: digest for digest, name in (line.split() for line in lines)}
    assert len(lines) == 3 and set(digests) == {r + ".pt" for r in ROLES}
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digests[path.name]
    obj = torch.load(path, map_location="cpu", weights_only=True)
    assert set(obj) == {"format", "actor", "hidden", "schema", "episode", "policy_role"}
    assert (obj["format"], obj["hidden"], obj["episode"], obj["policy_role"]) == (
        "gru_actor_v1", 128, episode, role)
    obs = config("observation")
    c = config("controller")
    names = ("z_rel_m z_rel_dot_mps z_inner_dot_mps iq_observed_A id_actual_A omega_mls_rad_s "
             "previous_normalized_request bus_voltage_V sin_magnetic_phase cos_magnetic_phase "
             "overload_exposure_fraction overload_recovery_fraction osc_e1 osc_e2 osc_r_m").split()
    schema = dict(names=names, centers=obs["centers"], scales=obs["scales"],
                  history=obs["history_steps"], history_period_s=obs["history_stride_s"],
                  iq_scale_A=c["i_max_A"], action_period_s=c["dt_outer_s"],
                  fixed_clock_ablation=False, onboard_sensors_only=True, action_dim=dim,
                  phase_parameters=[c[k] for k in ("T_p_nom_s", "tau_slow_s", "tau_fast_s", "r0_m")],
                  control="scalar", action_mapping="scalar_hold")
    if dim == 2:
        schema.update(r_gate_m=c["r_gate_m"], sector_max_delta_deg=c["delta_max_deg"],
                      control="phase", action_mapping="elliptical_sector_half_disk_65deg")
    assert obj["schema"] == schema
    actor = Actor(action_dim=dim)
    actor.load_state_dict(obj["actor"], strict=True)
    assert all(v.dtype == torch.float32 and torch.isfinite(v).all() for v in obj["actor"].values())
    return actor.eval()


def count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    torch.set_num_threads(1)
    assert {f.stem for f in CHECKPOINTS.glob("*.pt")} == set(ROLES)
    rng = np.random.default_rng(4)
    for role, (dim, episode) in ROLES.items():
        actor = load_actor(role)
        twin = torch.nn.ModuleList([Critic(action_dim=dim) for _ in range(2)])
        n, q = count(actor), count(twin[0])
        total = n + count(twin) + 1
        assert q == count(twin[1])
        assert (n, q, total) == {1: (72450, 72449, 217349), 2: (72708, 72577, 217863)}[dim]
        for frames in [np.zeros((91, 15)), *rng.normal(size=(5, 91, 15))]:
            a = actor.act(frames)
            assert np.array_equal(a, actor.act(frames)) and np.isfinite(a).all()
            assert np.max(np.abs(a)) <= 1
            if dim == 2:
                r, i = square_to_sector_half_disk(*a)
                assert math.hypot(r, i) <= 1 + 1e-12
                assert abs(math.degrees(math.atan2(i, r))) <= 65 + 1e-10
        print(f"{role} ep {episode}: SHA-256, schema, inference OK. Actor/Q/total {n}/{q}/{total}")


if __name__ == "__main__":
    main()
