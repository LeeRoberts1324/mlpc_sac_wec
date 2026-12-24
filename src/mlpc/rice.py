"""Causal slow adaptation of the reference angular frequency."""
import math

from src.config import config


class RiceFrequencyEstimator:
    def __init__(self, settings=None):
        c = settings or config("controller")
        self.band = c["rice_band"]
        self.nominal = 2 * math.pi / c["T_p_nom_s"]
        self.k_fast, self.k_slow, self.k_rice = (
            -math.expm1(-c["dt_inner_s"] / c[key])
            for key in ("tau_fast_s", "tau_slow_s", "rice_tau_s"))
        self.reset()

    def reset(self):
        self.q = None
        self.ms_q = 0.04
        self.ms_v = self.nominal ** 2 * self.ms_q
        self.omega = self.nominal

    def update(self, q, v):
        if self.q is None:
            self.mean = self.q = q
            self.v = v
        else:
            self.mean += self.k_slow * (q - self.mean)
            self.q += self.k_fast * (q - self.q)
            self.v += self.k_fast * (v - self.v)
            self.ms_q += self.k_rice * ((self.q - self.mean)**2 - self.ms_q)
            self.ms_v += self.k_rice * (self.v**2 - self.ms_v)
            raw = math.sqrt(max(self.ms_v, 1e-6) / max(self.ms_q, 1e-4))
            self.omega = max(self.band[0], min(self.band[1], raw))
        return self.omega
