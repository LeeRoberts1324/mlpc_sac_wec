"""Reward function (Equation 17) and multi group validation selection protocol (Section 4.1)."""
from __future__ import annotations

from typing import Sequence

import pandas as pd


def compute_step_reward(
    delta_E_net_J: float,
    delta_E_out_J: float,
    terminated: bool,
    buffer_entry_speeds_mps: Sequence[float] = (),
    substep_slips: Sequence[int] | int = (),
    delta_fallbacks: int = 0,
    *,
    lambda_out: float = 1.5,
    E_ref_J: float = 100.0,
    w_term: float = 10.0,
    w_imp: float = 0.20,
    v_soft_mps: float = 0.65,
    v_scale_mps: float = 0.10,
    w_slip: float = 4.0,
    c_slip: float = 5.0,
    w_fb: float = 0.10,
) -> float:
    """Evaluate Equation (17) outer loop step reward r_k with final substep slip cap."""
    r = (float(delta_E_net_J) - float(lambda_out) * float(delta_E_out_J)) / float(E_ref_J)
    if terminated:
        r -= float(w_term)
    for v_ent in buffer_entry_speeds_mps:
        excess = max(0.0, float(v_ent) - float(v_soft_mps))
        if excess > 0.0:
            r -= float(w_imp) * (excess / float(v_scale_mps)) ** 2
    if isinstance(substep_slips, int):
        slips_seq = (substep_slips,)
    else:
        slips_seq = tuple(int(n) for n in substep_slips)
    if slips_seq:
        r -= sum(float(w_slip) * float(n) for n in slips_seq[:-1])
        r -= min(float(w_slip) * float(slips_seq[-1]), float(c_slip))
    r -= float(w_fb) * float(delta_fallbacks)
    return float(r)


def select_validation_policy(dev_df: pd.DataFrame, *, lambda_out=1.5,
                             enforce_eta_out_pct=5.0, strict=True) -> pd.Series:
    """Select with all feasibility constraints; setting strict=False relaxes only backflow."""
    df = dev_df.copy()
    complete = df.dev_complete.astype(str).str.lower().isin(["true", "1"])
    feasible = df[complete & df.dev_slips.eq(0) & df.dev_fb.eq(0)].copy()
    feasible["pen_score_W"] = feasible.dev_net_W - lambda_out * feasible.dev_out_W
    feasible = feasible.dropna(subset=["pen_score_W"])
    pool = feasible
    if enforce_eta_out_pct is not None:
        pool = feasible[feasible.dev_eta_out_pct <= enforce_eta_out_pct]
    if pool.empty and not strict:
        pool = feasible
    if pool.empty:
        raise ValueError("No eligible validation checkpoint")
    return pool.sort_values(["pen_score_W", "dev_net_W"], ascending=False).iloc[0]
