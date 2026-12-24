import unittest

import numpy as np
import pandas as pd
import torch

from src.config import config
from src.rl.reward import compute_step_reward, select_validation_policy
from src.rl.training import train


class ToyEnvironment:
    def __init__(self):
        self.steps = 0

    def reset(self):
        return np.zeros((91, 15), dtype=np.float32)

    def step(self, action):
        self.steps += 1
        return self.reset(), dict(z_rel_m=0., v_rel_mps=0., solver_failure=self.steps == 2,
                                  reward_inputs=dict(delta_E_net_J=1., delta_E_out_J=0.))


class RewardTests(unittest.TestCase):
    def test_cap_only_final(self):
        self.assertEqual(compute_step_reward(100., 0., True, substep_slips=(3, 2)), -26.)
        self.assertEqual(compute_step_reward(0., 0., False, substep_slips=3), -5.)
        self.assertAlmostEqual(compute_step_reward(100., 20., False, [.75], (), 1), .4)

    def test_strict_feasibility(self):
        row = dict(dev_net_W=80., dev_out_W=2., dev_slips=0, dev_fb=0,
                   dev_complete=True, dev_eta_out_pct=6.)
        for key, value in [("dev_complete", "False"), ("dev_fb", 1), ("dev_slips", 1)]:
            with self.assertRaises(ValueError):
                select_validation_policy(pd.DataFrame([{**row, "dev_eta_out_pct": 4., key:value}]))
        with self.assertRaises(ValueError):
            select_validation_policy(pd.DataFrame([row]), strict=True)
        self.assertEqual(select_validation_policy(pd.DataFrame([row]), strict=False).pen_score_W, 77.)

    def test_scheduler_after_termination(self):
        torch.set_num_threads(1)
        for family in ("mlpc", "dcsac"):
            env = ToyEnvironment()
            c = dict(config("training"), episodes_per_seed=2, checkpoint_episodes=[1,2],
                     episode_duration_s=.08, replay_buffer_capacity=10, batch_size=2,
                     mlpc_warmup_steps=2, dcsac_warmup_steps=2, critic_pretrain_updates=2)
            saved = []
            agent = train(env, family, lambda ep, _: saved.append(ep), cfg=c)
            self.assertEqual((env.steps, saved), (6, [1,2]))
            n_joint = 1 if family == "mlpc" else 2
            self.assertEqual(int(next(iter(agent.actor_opt.state.values()))["step"]), n_joint)
            self.assertEqual(int(next(iter(agent.critic_opt.state.values()))["step"]), n_joint + 2)
