"""Causal baseline policies with explicit force to current conversion."""
import math

from src.config import config

BASE = config("baselines")
CTRL = config("controller")
GS_MLPC_SAME_OBJ = BASE["gs_mlpc_same_obj"]
GS_MAXP = BASE["gs_maxp"]


class LinearRC:
    def __init__(self, gamma_kt, gains=None, i_max_A=CTRL["i_max_A"]):
        gains = gains or BASE["linear_rc"]
        self.b_gain = gains["b_gain_Nspm"]
        self.k_gain = gains["k_gain_Npm"]
        if gamma_kt <= 0:
            raise ValueError("Positive gain required")
        self.gamma_kt = gamma_kt
        self.limit = i_max_A

    def command_A(self, v_rel_filt, z_rel_detrend=0.):
        iq = (self.b_gain * v_rel_filt + self.k_gain * z_rel_detrend) / self.gamma_kt
        return min(self.limit, max(-self.limit, iq))


class OptimalFixedDamping(LinearRC):
    def __init__(self, tide_m, gamma_kt):
        key = "zero_tide_Nspm" if tide_m == 0 else "other_tides_Nspm"
        super().__init__(gamma_kt, dict(b_gain_Nspm=BASE["ofd"][key], k_gain_Npm=0.))


def ofd_for_tide(tide_m, gamma_kt):
    return OptimalFixedDamping(tide_m, gamma_kt)


class FixedMLPC:
    def __init__(self, gains=None):
        params = gains or BASE["fixed_mlpc"]
        self.set_coefficients(params["amp_A"], params["delta_deg"])

    def set_coefficients(self, amp, angle):
        rad = math.radians(angle)
        self.I1, self.I2 = amp * math.cos(rad), amp * math.sin(rad)

    def command_A(self, e1, e2, g_env):
        return g_env * (self.I1 * e1 + self.I2 * e2)


class GainScheduledMLPC(FixedMLPC):
    def __init__(self, params=None):
        self.p = params or GS_MLPC_SAME_OBJ
        self.k = -math.expm1(-CTRL["dt_inner_s"] / self.p["stat_tau_s"])
        self.hold = round(CTRL["dt_outer_s"] / CTRL["dt_inner_s"])
        self.reset()

    def reset(self):
        self.ms_vi, self.ms_vo = 0.005, 0.05
        self.tick = 0

    def update_and_command_A(self, e1, e2, r, g_env, v_inner_est, v_rel):
        """Supply causal MLPC coordinates and gate at every inner tick."""
        p = self.p
        if self.tick % self.hold == 0:
            def scale(x, lo, hi):
                return max(0., min(1., (x - lo) / max(hi - lo, 1e-4)))

            sr = scale(r, p["r_lo_m"], p["r_hi_m"])
            rho = math.sqrt(max(self.ms_vi, 0.) / max(self.ms_vo, 1e-5))
            sv = scale(rho, p["rho_lo"], p["rho_hi"])
            amp = (p["amp_base_A"] + p["d_amp_r_A"] * sr
                   + p["d_amp_rho_A"] * sv + p["d_amp_e2_A"] * e2)
            angle = (p["delta_base_deg"] + p["d_delta_r_deg"] * sr
                     + p["d_delta_rho_deg"] * sv + p["d_delta_e2_deg"] * e2)
            bound = p["max_delta_deg"]
            self.set_coefficients(max(5., min(CTRL["i_max_A"], amp)), max(-bound, min(bound, angle)))
        self.ms_vi += self.k * (v_inner_est**2 - self.ms_vi)
        self.ms_vo += self.k * ((v_rel + v_inner_est)**2 - self.ms_vo)
        self.tick += 1
        return self.command_A(e1, e2, g_env)
