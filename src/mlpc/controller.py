"""Causal envelope gated synthesis and the sector bijection."""
import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from src.config import config


def square_to_sector_half_disk(
    a1: float,
    a2: float,
    max_delta_deg: float = 65.0,
) -> Tuple[float, float]:
    """Continuous bijection mapping normalized SAC action (a1, a2) in [-1, 1]^2
    onto the closed dissipative cone:
        D_{delta_max} = {(kR, kI) : sqrt(kR^2 + kI^2) <= 1, |atan2(kI, kR)| <= delta_max}.

    Key properties (Section 3.2, Equation (16)):
      - Eliminates sqrt(2) corner overcurrent from naive box clipping;
      - Eliminates the zero current phase singularity at I = 0;
      - Maps (a1, a2) = (0, 0) to the pure damping initialization center (0.5, 0.0).
    """
    u = 0.5 * (float(np.clip(a1, -1.0, 1.0)) + 1.0)  # [0, 1]
    v = float(np.clip(a2, -1.0, 1.0))                # [-1, 1]
    x = u * math.sqrt(max(0.0, 1.0 - 0.5 * v * v))
    y = v * math.sqrt(max(0.0, 1.0 - 0.5 * u * u))
    amp = min(1.0, math.hypot(x, y))
    if amp <= 1e-12:
        return 0.0, 0.0
    theta_half = math.atan2(y, max(0.0, x))  # [-pi/2, pi/2]
    delta = (float(max_delta_deg) / 90.0) * theta_half
    return amp * math.cos(delta), amp * math.sin(delta)


def sector_half_disk_to_square(
    kR: float,
    kI: float,
    max_delta_deg: float = 65.0,
) -> Tuple[float, float]:
    """Exact analytic inverse of `square_to_sector_half_disk`."""
    amp = math.hypot(float(kR), float(kI))
    if amp <= 1e-12:
        return -1.0, 0.0
    amp = min(1.0, amp)
    delta = math.atan2(float(kI), max(1e-12, float(kR)))
    max_rad = math.radians(float(max_delta_deg))
    theta_half = float(np.clip(delta, -max_rad, max_rad)) * (90.0 / float(max_delta_deg))
    x = amp * math.cos(theta_half)
    y = amp * math.sin(theta_half)
    s = x * x - y * y
    u2 = 0.5 * (2.0 + s - math.sqrt(max(0.0, (2.0 + s) ** 2 - 8.0 * x * x)))
    v2 = 0.5 * (2.0 - s - math.sqrt(max(0.0, (2.0 - s) ** 2 - 8.0 * y * y)))
    u = float(np.clip(math.sqrt(max(0.0, u2)), 0.0, 1.0))
    v = math.copysign(min(1.0, math.sqrt(max(0.0, v2))), y)
    return 2.0 * u - 1.0, v


class MLPCInnerLoopState:
    z_slow: float = 0.0
    z_fast: float = 0.0
    v_fast: float = 0.0
    z_prev: float = 0.0
    initialized: bool = False


MLPCInnerLoopState = dataclass(MLPCInnerLoopState)


class EnvelopeGatedMLPC:
    """Inner tick synthesis with dimensionless actions held across outer ticks."""

    def __init__(self, settings=None):
        c = settings or config("controller")
        self.dt_s = c["dt_inner_s"]
        self.omega_ref = 2 * math.pi / c["T_p_nom_s"]
        self.c_fast = -math.expm1(-self.dt_s / c["tau_fast_s"])
        self.c_slow = -math.expm1(-self.dt_s / c["tau_slow_s"])
        self.r0_m = c["r0_m"]
        self.r_gate_m = c["r_gate_m"]
        self.i_max_A = c["i_max_A"]
        self.delta_max_deg = c["delta_max_deg"]
        self.state = MLPCInnerLoopState()

    def reset(self, z_rel0: float = 0.0) -> None:
        self.state = MLPCInnerLoopState(
            z_slow=float(z_rel0),
            z_fast=float(z_rel0),
            v_fast=0.0,
            z_prev=float(z_rel0),
            initialized=True,
        )

    def update_coordinates(self, z_rel: float) -> Tuple[float, float, float, float]:
        """Advance causal LPFs by one 10 ms tick and return (e1, e2, r, g_env)."""
        st = self.state
        if not st.initialized:
            self.reset(z_rel)
            st = self.state
        v_raw = (float(z_rel) - st.z_prev) / self.dt_s
        st.z_prev = float(z_rel)
        st.z_slow += self.c_slow * (float(z_rel) - st.z_slow)
        st.z_fast += self.c_fast * (float(z_rel) - st.z_fast)
        st.v_fast += self.c_fast * (v_raw - st.v_fast)

        b1 = st.v_fast / self.omega_ref
        b2 = st.z_fast - st.z_slow
        r = math.hypot(b1, b2)
        denom = max(r, self.r0_m)
        e1 = b1 / denom
        e2 = b2 / denom
        g_env = 1.0 if self.r_gate_m <= 0.0 else min(1.0, r / self.r_gate_m)
        return e1, e2, r, g_env

    def synthesize_current_A(
        self,
        a1: float,
        a2: float,
        e1: float,
        e2: float,
        g_env: float,
    ) -> Tuple[float, float, float]:
        """Map (a1, a2) -> (I1, I2) in D_{delta_max} and return (i_q_star_A, I1_A, I2_A).

        By Cauchy--Schwarz, |i_q_star_A| <= g_env * sqrt(I1^2 + I2^2) <= I_max holds
        globally at every tick regardless of how fast (a1, a2) vary.
        """
        kR, kI = square_to_sector_half_disk(a1, a2, self.delta_max_deg)
        I1 = self.i_max_A * kR
        I2 = self.i_max_A * kI
        iq_star = g_env * (I1 * e1 + I2 * e2)
        return iq_star, I1, I2
