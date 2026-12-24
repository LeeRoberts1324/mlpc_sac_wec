"""Check initialization, optimizer isolation, schedules and validation ranking."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if not __debug__:
    raise RuntimeError("Verification requires Python assertions")

import math

import numpy as np
import torch

from src.baselines.controllers import GainScheduledMLPC, GS_MLPC_SAME_OBJ, ofd_for_tide
from src.config import config
from src.evaluation import table
from src.mlpc.rice import RiceFrequencyEstimator
from src.rl.reward import compute_step_reward, select_validation_policy
from src.rl.sac import Actor
from src.rl.training import make_agent, terminal, warmup_action


def check_protocol():
    c = config("training")
    assert c["episodes_per_seed"] == 90 and c["episode_duration_s"] == 80
    assert c["checkpoint_episodes"] == [45, 60, 75, 90] and not c["early_stopping"]
    assert c["max_outer_steps"] == 90 * 80 / config("controller")["dt_outer_s"]
    assert c["lambda_out_sweep"] == [0., .3, .8, 1.5, 3.]
    assert c["history_sweep"] == [1, 91] and c["gate_sweep_m"] == [0., .22]
    assert c["mlpc_warmup_ou_rho"] == .92 and c["mlpc_warmup_ou_sigma"] == .385
    assert c["critic_pretrain_updates"] == 200 and c["batch_size"] == 64
    assert c["grad_clip_norm"] == c["smooth_l1_beta"] == 5
    assert c["replay_buffer_capacity"] == 80000 and c["discount_gamma"] == .995
    assert c["learning_rate"] == 3e-4 and c["target_tau"] == .005
    assert c["alpha_init"] == .05 and c["alpha_bounds"] == [.01, 1.] and c["target_entropy"] == -1.
    assert c["output_init_bounds"] == [-.003, .003] and c["log_std_bounds"] == [-5, 2]
    limits = c["termination_limits"]
    assert not terminal(dict(z_rel_m=-.57, v_rel_mps=3.), limits)
    assert terminal(dict(z_rel_m=1.19, v_rel_mps=0.), limits)
    assert terminal(dict(z_rel_m=0., v_rel_mps=-3.1), limits)
    assert terminal(dict(solver_failure=True), limits)
    assert compute_step_reward(0, 0, False, substep_slips=[2, 3]) == -13
    for kind, dim, std, warm, interval, bound in [
        ("mlpc", 2, -1.35, 3600, 4, .55), ("dcsac", 1, -1., 1280, 3, .20)]:
        assert c[kind + "_warmup_steps"] == warm and c[kind + "_update_interval"] == interval
        assert c[kind + "_warmup_clip"] == bound
        rng = np.random.default_rng(6)
        a = np.zeros(dim)
        for _ in range(warm):
            a = warmup_action(kind, a, rng, c)
            assert np.max(np.abs(a)) <= bound
        agent = make_agent(kind)
        for actor in (agent.actor, Actor(action_dim=dim)):
            output = actor.head[-1]
            assert output.weight.abs().max().item() <= .003000001
            assert torch.all(output.bias[:dim] == 0) and torch.all(output.bias[dim:] == std)
        frames = torch.randn(3, 91, 15)
        batch = (frames, torch.zeros(3, dim), torch.ones(3, 1), frames, torch.zeros(3, 1))
        before = [x.detach().clone() for x in agent.actor.parameters()]
        q = next(agent.critics.parameters()).detach().clone()
        temperature = agent.log_alpha.item()
        agent.update_critics_only(batch)
        assert all(torch.equal(x, y) for x, y in zip(before, agent.actor.parameters()))
        assert agent.log_alpha.item() == temperature and not torch.equal(q, next(agent.critics.parameters()))
        assert all(math.isfinite(v) for v in agent.update(batch).values())
        assert any(not torch.equal(x, y) for x, y in zip(before, agent.actor.parameters()))
        print(f"{kind}: initial log std {std:.2f}, {warm} warmup steps, critic and joint updates OK")


def check_selection():
    df = table("validation_milestones")
    assert len(df) == 60 and df.dev_cases.eq(9).all()
    assert not df.duplicated(["policy_id", "episode"]).any()
    np.testing.assert_allclose(df.dev_eta_out_pct, 100 * df.dev_out_W / df.dev_in_W)
    feasible = df.dev_complete & df.dev_slips.eq(0) & df.dev_fb.eq(0)
    assert feasible.sum() == 48 and (feasible & df.dev_eta_out_pct.le(5)).sum() == 42
    best = select_validation_policy(df, strict=True)
    assert (best.policy_id, best.episode, round(best.pen_score_W, 2)) == ("G2-S3", 75, 369.83)
    uncapped = select_validation_policy(df, enforce_eta_out_pct=None, strict=True)
    assert uncapped.name == best.name
    records = table("mlpc_seed_selection").set_index("policy_id")
    assert len(records) == 15
    for key, group in df.groupby("policy_id"):
        assert sorted(group.episode) == [45, 60, 75, 90]
        selected = select_validation_policy(group)
        assert records.loc[key, "selected_ep"] == selected.episode
        assert math.isclose(records.loc[key, "dev_pen_score_W"], selected.pen_score_W)
    winners = [select_validation_policy(g).policy_id for _, g in df.groupby(df.policy_id.str[:2])]
    assert winners == records[records.is_group_winner].index.tolist()
    assert records.loc[winners].sort_values("dev_pen_score_W").index.tolist() == (
        records.loc[winners].sort_values("holdout_net_W").index.tolist())
    print("Validation: 42/60 eligible, G2-S3 episode 75, score 369.83 W. Group winners:", winners)


def check_baselines():
    assert ofd_for_tide(0., 1.).b_gain == 4400 and ofd_for_tide(-.15, 1.).b_gain == 3800
    p = GS_MLPC_SAME_OBJ
    assert [p[k] for k in ("amp_base_A", "delta_base_deg", "d_amp_r_A", "d_delta_r_deg",
                           "d_amp_rho_A", "d_delta_rho_deg")] == [
        42.807504685094116, -39.68164067649334, 7.362692813652914, 9.442719099991582, 0., 0.]
    gs = GainScheduledMLPC()
    gs.update_and_command_A(1, 0, 0., 1., 0., 0.)
    first = gs.I1, gs.I2
    assert math.isclose(math.hypot(*first), p["amp_base_A"])
    gs.update_and_command_A(1, 0, 1., 1., 0., 0.)
    assert (gs.I1, gs.I2) == first
    gs.update_and_command_A(1, 0, 1., 1., 0., 0.)
    assert math.isclose(math.hypot(gs.I1, gs.I2), p["amp_base_A"] + p["d_amp_r_A"])
    estimator = RiceFrequencyEstimator()
    for t in np.arange(0, 180, .01):
        om = estimator.update(math.sin(2*t), 2 * math.cos(2*t))
        assert .70 <= om <= 2.50
    assert abs(om - 2) < .06
    print("OFD, gain schedule and causal Rice estimator OK")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(6)
    check_protocol()
    check_selection()
    check_baselines()
