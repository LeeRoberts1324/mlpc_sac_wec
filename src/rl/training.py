"""Environment independent outer step scheduler. Supply a simulator and validation callback."""
import math

import numpy as np

from src.config import config
from src.rl.reward import compute_step_reward
from src.rl.sac import ReplayBuffer, SoftActorCritic


def make_agent(family, cfg=None, device="cpu"):
    c = cfg or config("training")
    return SoftActorCritic(
        obs_dim=c["obs_dim"], action_dim=c["action_dims"][family], hidden_dim=c["hidden_dim"],
        lr=c["learning_rate"], gamma=c["discount_gamma"], tau=c["target_tau"],
        alpha0=c["alpha_init"], alpha_min=c["alpha_bounds"][0], alpha_max=c["alpha_bounds"][1],
        target_entropy=c["target_entropy"], beta=c["smooth_l1_beta"], grad_clip=c["grad_clip_norm"],
        memoryless=c["history_steps"] == 1, device=device,
        actor_options=dict(initial_log_std=c["initial_log_std_" + family],
                           output_bounds=c["output_init_bounds"], log_bounds=c["log_std_bounds"]))


def terminal(signals, limits):
    lo, hi = limits["z_rel_m"]
    return (bool(signals.get("solver_failure", False)) or not lo <= signals["z_rel_m"] <= hi
            or not abs(signals["v_rel_mps"]) <= limits["abs_v_rel_mps"])


def warmup_action(family, previous, rng, c):
    bound = c[family + "_warmup_clip"]
    if family == "dcsac":
        return rng.uniform(-bound, bound, 1)
    rho = c["mlpc_warmup_ou_rho"]
    innovation = math.sqrt(1 - rho**2) * c["mlpc_warmup_ou_sigma"]
    return np.clip(rho * previous + innovation * rng.standard_normal(2), -bound, bound)


def train(env, family, on_checkpoint, *, cfg=None, rng_seed=0, device="cpu"):
    """reset() returns a scaled history. step(action) returns (history, signals).

    Signals include z_rel_m, v_rel_mps, optional solver_failure and a reward_inputs
    dict of energy deltas and chronological substep events for compute_step_reward.
    The environment must supply finite terminal histories. Horizon truncation
    keeps bootstrapping. on_checkpoint(episode, agent) runs synchronously.
    """
    c = cfg or config("training")
    horizon = round(c["episode_duration_s"] / config("controller")["dt_outer_s"])
    steps, warm = 0, c[family + "_warmup_steps"]
    dim = c["action_dims"][family]
    agent = make_agent(family, c, device)
    buf = ReplayBuffer(c["replay_buffer_capacity"], c["history_steps"], c["obs_dim"], dim, rng_seed)
    rng = np.random.default_rng(rng_seed)
    weights = {k.removeprefix("reward_"): v for k, v in c.items() if k.startswith("reward_")}

    def sample():
        return buf.sample(c["batch_size"], device=agent.device)

    for episode in range(1, c["episodes_per_seed"] + 1):
        frames = np.array(env.reset(), copy=True)
        action = np.zeros(dim)
        for _ in range(horizon):
            if steps < warm:
                action = warmup_action(family, action, rng, c)
            else:
                action = agent.actor.act(frames, deterministic=False)
            after, signals = env.step(action)
            done = terminal(signals, c["termination_limits"])
            reward = compute_step_reward(terminated=done, **signals["reward_inputs"], **weights)
            buf.add(frames, action, reward, after, done)
            frames = np.array(after, copy=True)
            steps += 1
            if steps == warm:
                for _ in range(c["critic_pretrain_updates"]):
                    agent.update_critics_only(sample())
            elif steps > warm and steps % c[family + "_update_interval"] == 0:
                agent.update(sample())
            if done:
                break
        if episode in c["checkpoint_episodes"]:
            on_checkpoint(episode, agent)
    return agent
