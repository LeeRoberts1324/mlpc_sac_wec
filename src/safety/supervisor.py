"""Predictive safety screen over one 10 ms step with explicit device parameter injection.

The bundled example uses generic illustrative values rather than the authors' identified WEC.
Pass --plant-config to the demonstration or verification scripts to evaluate another device.
"""
from __future__ import annotations

from typing import NamedTuple
from math import cos, exp, hypot, pi, sin, sqrt
from typing import Dict, Optional, Tuple

import numpy as np



class DriveSafetyParams(NamedTuple):
    fpk_N: float
    lead_m: float
    j_eq_kgm2: float
    b_r_Nmsprad: float
    gear_ratio: float
    pole_pairs: int
    psi_f_Wb: float
    k_t_Nm_per_A: float
    r_s_ohm: float
    r_on_ohm: float
    l_d_H: float
    l_q_H: float
    c_dc_F: float
    v_bat_V: float
    r_bat_ohm: float
    i_max_A: float
    i_peak_A: float
    id_floor_A: float
    voltage_margin: float
    iq_slew_A_per_s: float
    tau_iq_s: float
    m_red_kg: float
    hard_lower_m: float
    hard_upper_m: float
    v_max_mps: float
    g_sync_min_J: float
    warn_V: float
    safe_V: float
    tau_acc_s: float
    a_free_clip_mps2: float
    bus_floor_V: float


def drive_params(plant, settings):
    d = plant["drive"]
    return DriveSafetyParams(
        fpk_N=d["F_pk"],
        lead_m=d["mls_lead"],
        j_eq_kgm2=d["J_eq"],
        b_r_Nmsprad=d["b_r"],
        gear_ratio=d["gear_ratio"],
        pole_pairs=d["pole_pairs"],
        psi_f_Wb=d["k_t"] / (1.5 * d["pole_pairs"]),
        k_t_Nm_per_A=d["k_t"],
        r_s_ohm=d["R_s"],
        r_on_ohm=d["r_on"],
        l_d_H=d["L_s"],
        l_q_H=d["L_s"],
        c_dc_F=d["C_dc"],
        v_bat_V=d["V_bat"],
        r_bat_ohm=d["R_bat"],
        i_max_A=settings["i_max_A"],
        i_peak_A=d["i_peak"],
        id_floor_A=d["id_floor"],
        voltage_margin=d["voltage_margin"],
        iq_slew_A_per_s=d["iq_slew"],
        tau_iq_s=settings["tau_cur_s"],
        m_red_kg=d["m_red"],
        hard_lower_m=d["hard_lower"],
        hard_upper_m=d["hard_upper"],
        v_max_mps=settings["v_max_mps"],
        g_sync_min_J=settings["g_sync_min_J"],
        warn_V=settings["warn_V"],
        safe_V=settings["safe_V"],
        tau_acc_s=settings["tau_acc_s"],
        a_free_clip_mps2=settings["a_free_clip_mps2"],
        bus_floor_V=d["bus_floor"],
    )


class ElectricalSnapshot(NamedTuple):
    magnetic_offset_m: float
    rotor_rad_s: float
    id_A: float
    iq_A: float
    bus_V: float
    inhibited: bool = False


class OneStepSafetySupervisor:
    """10 ms causal predictive safety layer with optional dense grid auditing."""

    def __init__(self, params: DriveSafetyParams, dt_s: float = 0.010):
        self.p = params
        self.dt_s = float(dt_s)
        self.kappa = 2.0 * pi / params.lead_m
        self.h_lead = params.lead_m / (2.0 * pi)
        self.inv_m_red = 1.0 / params.m_red_kg
        self.mu_eq = 1.0 / (self.inv_m_red + (self.h_lead ** 2) / params.j_eq_kgm2)
        self.pot_J = params.fpk_N / self.kappa
        self.c_acc = 1.0 - exp(-self.dt_s / params.tau_acc_s)
        self.plan_k = params.voltage_margin / sqrt(3.0)
        self.reset()

    def reset(self) -> None:
        self._prev_v_rel: Optional[float] = None
        self._prev_f_pto: float = 0.0
        self._a_free_filt: float = 0.0

    def update_free_accel(self, v_rel: float, f_m_prev_N: float) -> float:
        """Equation (18): causal filtered unforced relative acceleration estimate."""
        if self._prev_v_rel is not None:
            a_raw = (float(v_rel) - self._prev_v_rel) / self.dt_s + self.inv_m_red * float(f_m_prev_N)
            a_clip = max(-self.p.a_free_clip_mps2, min(self.p.a_free_clip_mps2, a_raw))
            self._a_free_filt += self.c_acc * (a_clip - self._a_free_filt)
        self._prev_v_rel = float(v_rel)
        return float(self._a_free_filt)

    def rollout_candidate(
        self,
        u_norm: float,
        z_rel0: float,
        v_rel0: float,
        a_free: float,
        elec: ElectricalSnapshot,
        n_sub: int = 20,
    ) -> Dict[str, object]:
        """Integrate coupled magnetic lead screw, generator, and DC bus dynamics over 10 ms in 0.5 ms substeps."""
        p = self.p
        dt_sub = self.dt_s / n_sub
        half_dt = 0.5 * dt_sub
        iq_target = 0.0 if elec.inhibited else float(u_norm) * p.i_max_A

        pp_ng = p.pole_pairs * p.gear_ratio
        r_tot = p.r_s_ohm + p.r_on_ohm
        max_diq = p.iq_slew_A_per_s * dt_sub
        alpha_iq = dt_sub / (p.tau_iq_s + dt_sub)

        eps_m = float(elec.magnetic_offset_m)
        omega = float(elec.rotor_rad_s)
        id_A = float(elec.id_A)
        iq_A = float(elec.iq_A)
        bus_V = float(elec.bus_V)

        q_rel = float(z_rel0)
        v_rel = float(v_rel0)
        q_min, q_max = 1e9, -1e9
        max_abs_v, max_dq2 = 0.0, 0.0
        min_plan_V, min_sync_J = 1e9, 1e9
        crossings = 0
        well0 = int((self.kappa * eps_m + pi) // (2.0 * pi))

        for _ in range(n_sub):
            we = pp_ng * omega
            avail_V = self.plan_k * max(bus_V, 0.0)
            vd0 = -we * p.l_q_H * iq_target
            vq0 = p.r_s_ohm * iq_target + we * p.psi_f_Wb
            req_0 = hypot(vd0, vq0)
            if req_0 <= avail_V:
                id_cmd, req_V, iq_cmd = 0.0, req_0, iq_target
            else:
                denom = p.r_s_ohm ** 2 + (we * p.l_d_H) ** 2
                id_star = -(p.r_s_ohm * vd0 + we * p.l_d_H * vq0) / denom if denom > 1e-12 else 0.0
                id_cmd = max(p.id_floor_A, min(0.0, id_star))
                vd_fw = p.r_s_ohm * id_cmd - we * p.l_q_H * iq_target
                vq_fw = p.r_s_ohm * iq_target + we * (p.l_d_H * id_cmd + p.psi_f_Wb)
                req_V = hypot(vd_fw, vq_fw)
                iq_cmd = iq_target * (avail_V / req_V) if (req_V > avail_V and req_V > 1e-9) else iq_target

            min_plan_V = min(min_plan_V, avail_V - req_V)

            diq = max(-max_diq, min(max_diq, iq_cmd - iq_A))
            iq_next = iq_A + alpha_iq * diq
            id_next = id_A + alpha_iq * (id_cmd - id_A)
            iq_mid = 0.5 * (iq_A + iq_next)
            id_mid = 0.5 * (id_A + id_next)

            f_mag0 = p.fpk_N * sin(self.kappa * eps_m)
            a_rel = a_free - self.inv_m_red * f_mag0
            v_mid = v_rel + half_dt * a_rel
            eps_mid = eps_m + half_dt * (v_mid + self.h_lead * omega)
            f_mag_mid = p.fpk_N * sin(self.kappa * eps_mid)
            omega_next = (
                omega + dt_sub * (p.gear_ratio * p.k_t_Nm_per_A * iq_mid - self.h_lead * f_mag_mid) / p.j_eq_kgm2
            ) / (1.0 + half_dt * p.b_r_Nmsprad / p.j_eq_kgm2)
            omega_mid = 0.5 * (omega + omega_next)

            eps_next = eps_m + dt_sub * (v_mid + self.h_lead * omega_mid)
            a_rel_end = a_free - self.inv_m_red * (p.fpk_N * sin(self.kappa * eps_next))
            v_next = v_rel + 0.5 * dt_sub * (a_rel + a_rel_end)
            q_rel += 0.5 * dt_sub * (v_rel + v_next)
            v_rel = v_next

            p_shaft = p.gear_ratio * p.k_t_Nm_per_A * iq_mid * omega_mid
            p_loss = 1.5 * r_tot * (id_mid * id_mid + iq_mid * iq_mid)
            i_dc_gen = (-p_shaft - p_loss) / max(bus_V, p.bus_floor_V)
            k_rc = dt_sub / (p.c_dc_F * p.r_bat_ohm)
            bus_V = (bus_V + (dt_sub / p.c_dc_F) * i_dc_gen + k_rc * p.v_bat_V) / (1.0 + k_rc)

            eps_m, omega, id_A, iq_A = eps_next, omega_next, id_next, iq_next
            q_min = min(q_min, q_rel)
            q_max = max(q_max, q_rel)
            max_abs_v = max(max_abs_v, abs(v_rel))
            max_dq2 = max(max_dq2, id_A * id_A + iq_A * iq_A)

            well_now = int((self.kappa * eps_m + pi) // (2.0 * pi))
            if well_now != well0:
                crossings += abs(well_now - well0)
                well0 = well_now
                min_sync_J = min(min_sync_J, 0.0)
            nu = v_rel + self.h_lead * omega
            g = 2.0 * self.pot_J - 0.5 * self.mu_eq * nu * nu - self.pot_J * (1.0 - cos(self.kappa * eps_m))
            min_sync_J = min(min_sync_J, g)

        stroke_lo = q_min - p.hard_lower_m
        stroke_hi = p.hard_upper_m - q_max
        speed_m = p.v_max_mps - max_abs_v
        mag_m = min_sync_J - p.g_sync_min_J
        hard_bad = (
            stroke_lo < -1e-10
            or stroke_hi < -1e-10
            or speed_m < -1e-10
            or mag_m < -1e-10
            or crossings > 0
            or sqrt(max_dq2) > p.i_peak_A
        )
        return dict(
            hard_bad=hard_bad,
            hard_margin=min(stroke_lo, stroke_hi, speed_m, mag_m),
            crossings=crossings,
            min_planning_V=min_plan_V,
            rotor_end_rad_s=omega,
        )

    def supervise(
        self,
        iq_star_A: float,
        z_rel0: float,
        v_rel0: float,
        a_free: float,
        elec: ElectricalSnapshot,
        dense_grid_points: int = 0,
    ) -> Tuple[float, str]:
        """Supervise candidate current command via Equation (19).

        Returns (i_q_cmd_A, status) where status in {'pass', 'override', 'fallback'}.
        Set `dense_grid_points=41` or `101` to run the dense grid candidate audit.
        """
        if dense_grid_points == 11:
            dense_grid_points = 0
        if elec.inhibited:
            iq_star_A = 0.0
        u_req = float(np.clip(iq_star_A / self.p.i_max_A, -1.0, 1.0))
        speed = elec.rotor_rad_s
        sgn = 1.0 if speed >= 0.0 else -1.0

        nom = self.rollout_candidate(u_req, z_rel0, v_rel0, a_free, elec)
        if (not nom["hard_bad"]) and not (
            nom["min_planning_V"] < self.p.warn_V and abs(nom["rotor_end_rad_s"]) > abs(speed)
        ):
            return u_req * self.p.i_max_A, "pass"

        if dense_grid_points > 0:
            grid = np.linspace(-1.0, 1.0, dense_grid_points).tolist()
            options = list(dict.fromkeys([u_req] + grid))
        else:
            options = list(dict.fromkeys((
                u_req, -sgn, -sgn * 0.75, -sgn * 0.5,
                0.5 * u_req, 0.0, -0.5 * u_req, -u_req,
                sgn * 0.5, sgn * 0.75, sgn,
            )))
        if elec.inhibited:
            options = [0.0]
        braking_set = {-sgn, -sgn * 0.75, -sgn * 0.5, 0.0}
        eligible, fallback_pool = [], []

        for u_c in options:
            res = nom if u_c == u_req else self.rollout_candidate(u_c, z_rel0, v_rel0, a_free, elec)
            fallback_pool.append((
                int(res["crossings"] == 0),
                int(u_c in braking_set or (u_c * sgn <= 0.0 and dense_grid_points > 0)),
                float(res["hard_margin"]),
                -abs(float(res["rotor_end_rad_s"])),
                float(u_c),
            ))
            if not res["hard_bad"]:
                mv = float(res["min_planning_V"])
                eligible.append((mv >= self.p.safe_V, -abs(float(res["rotor_end_rad_s"])), mv, -abs(u_c - u_req), float(u_c)))

        if eligible:
            return max(eligible)[-1] * self.p.i_max_A, "override"
        return max(fallback_pool)[-1] * self.p.i_max_A, "fallback"
