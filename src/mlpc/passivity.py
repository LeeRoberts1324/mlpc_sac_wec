"""Frozen band certificate and time varying switching counterexample."""
import math
from typing import Dict

import numpy as np


def sampled_data_port_ab(
    omega_rad_s: np.ndarray,
    *,
    dt_s: float = 0.010,
    omega_ref_rad_s: float = 2.0 * math.pi / 4.50,
    tau_fast_s: float = 0.05,
    tau_slow_s: float = 4.50,
    tau_cur_s: float = 0.001,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized A(omega) and B(omega) in Re Z_e(omega) = K_0 * [A(omega) cos(delta) + B(omega) sin(delta)]."""
    w = np.asarray(omega_rad_s, dtype=np.float64)
    z_inv = np.exp(-1j * w * dt_s)
    c_f = 1.0 - math.exp(-dt_s / tau_fast_s)
    c_s = 1.0 - math.exp(-dt_s / tau_slow_s)
    H_f = c_f / (1.0 - (1.0 - c_f) * z_inv)
    H_s = c_s / (1.0 - (1.0 - c_s) * z_inv)
    D_v = (1.0 - z_inv) / dt_s
    H_0 = (1.0 - z_inv) / (1j * w * dt_s)
    H_cur = 1.0 / (1.0 + 1j * w * tau_cur_s)

    common = (z_inv * H_0 * H_cur) / (1j * w)
    Z_inphase = common * (H_f * D_v / omega_ref_rad_s)
    Z_quad = common * (H_f - H_s)
    return np.real(Z_inphase), np.real(Z_quad)


def verify_frozen_sector_dissipativity(
    delta_max_deg: float = 65.0,
    omega_min: float = 0.91,
    omega_max: float = 2.77,
    n_grid: int = 2000,
    **filter_settings,
) -> Dict[str, float | bool]:
    """Verify frozen parameter sampled data port dissipativity over Omega = [omega_min, omega_max]."""
    w = np.linspace(omega_min, omega_max, n_grid)
    A, B = sampled_data_port_ab(w, **filter_settings)
    delta_crit_deg = np.degrees(np.arctan2(A, np.abs(B)))
    min_crit = float(np.min(delta_crit_deg))
    d_rad = math.radians(delta_max_deg)
    min_re_cone = float(np.min(A * math.cos(d_rad) - np.abs(B) * math.sin(d_rad)))
    min_re_90 = float(np.min(-np.abs(B)))
    return {
        "omega_min_rad_s": omega_min,
        "omega_max_rad_s": omega_max,
        "A_strictly_positive": bool(np.all(A > 0.0)),
        "delta_crit_deg": round(min_crit, 3),
        "cone_angle_deg": float(delta_max_deg),
        "angle_margin_deg": round(min_crit - delta_max_deg, 3),
        "min_Re_Ze_on_cone": round(min_re_cone, 6),
        "min_Re_Ze_at_90deg": round(min_re_90, 6),
        "strictly_dissipative_frozen_nominal_band": bool(min_re_cone > 0.0),
    }


def run_adversarial_20ms_switching_counterexample(
    cone_angle_deg=64.0, amp_A=60.0, heave_amp_m=0.45, period_s=4.50, k_em_N_per_A=1.0
):
    """Ideal sinusoidal coordinates. Unit electromagnetic gain by default."""
    if not math.isfinite(k_em_N_per_A) or k_em_N_per_A <= 0:
        raise ValueError("Specify a positive finite gain")
    dt = 0.010
    w = 2 * math.pi / period_s
    t = np.arange(round(10 * period_s / dt)) * dt
    x, y = np.cos(w * t), np.sin(w * t)
    velocity = heave_amp_m * w * x
    d = math.radians(cone_angle_deg)
    a = amp_A * math.cos(d) * x
    b = amp_A * math.sin(d) * y
    pos, neg = a + b, a - b
    # Decisions depend only on the first sample of each two tick interval.
    first = np.arange(len(t)) // 2 * 2
    plus = (pos[first] * velocity[first]) < (neg[first] * velocity[first])
    switched = np.where(plus, pos, neg)
    gated = np.where(switched[first] * velocity[first] < 0, switched, 0.)
    factor = math.cos(d) - 2 / math.pi * math.sin(d)

    def power(current):
        return float(k_em_N_per_A * np.mean(current * velocity))

    return dict(fixed_P_abs_W=power(pos),
                continuous_quadrant_W=k_em_N_per_A * amp_A * heave_amp_m * w * factor / 2,
                phase_20ms_W=power(switched), amplitude_phase_20ms_W=power(gated),
                critical_bangbang_angle_deg=math.degrees(math.atan(math.pi / 2)))
