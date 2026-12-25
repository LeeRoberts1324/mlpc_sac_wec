"""Recompute paired statistics from anonymous cases and check published aggregates."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if not __debug__:
    raise RuntimeError("Verification requires Python assertions")

import json

import numpy as np
import pandas as pd

from src.evaluation import MAIN, MEDIAN, POST, RESULTS, WAVES, nominal_tables, table


def summary(name):
    return json.loads((RESULTS / (name + ".json")).read_text(encoding="utf-8"))


def rounded(values, expected, decimals=2):
    np.testing.assert_array_equal(np.round(np.asarray(values), decimals), expected)


def check_nominal():
    raw = table("nominal_case_metrics")
    tide, pairs = nominal_tables(raw)
    for calculated, name in [(tide, "table4_per_tide"), (pairs, "paired_wave_statistics")]:
        pd.testing.assert_frame_equal(calculated, table(name), check_exact=False,
                                      rtol=1e-9, atol=1e-14, check_dtype=False)
    # Independent transcription of Table 4. Each pair is mean, sample SD.
    rounded(tide[["mean_net_W", "sd_net_W"]].values.reshape(7, 12), [
        [357.57,13.43,330.26,14.21,322.55,11.22,313.34,10.86,292.60,9.49,240.94,8.51],
        [360.32,13.57,331.77,13.68,323.63,11.21,315.97,12.71,296.24,9.61,239.57,8.18],
        [355.89,13.33,328.12,13.51,314.73,11.54,307.04,8.79,299.56,9.89,235.53,8.42],
        [339.31,12.91,316.57,13.44,293.01,11.22,291.53,18.02,296.65,8.82,225.08,8.81],
        [289.08,13.42,279.91,13.62,239.16,9.07,264.21,10.94,270.45,8.70,199.95,9.17],
        [349.81,13.15,324.17,13.50,308.32,11.10,303.75,14.41,296.45,9.02,232.33,8.45],
        [340.43,13.09,317.32,13.49,298.62,10.60,298.42,10.98,291.10,9.03,228.21,8.53]])
    avg = tide[tide.scope == "all"]
    rounded(avg[["mean_out_W", "sd_out_W"]], [[7.29,.45],[5.58,.96],[5.06,.47],
                                               [27.79,2.14],[4.28,.30],[.15,.02]])
    rounded(avg[["ci95_lo_W", "ci95_hi_W"]], [[326.70,354.17],[303.17,331.48],[287.50,309.74],
                                             [286.90,309.94],[281.63,300.57],[219.26,237.17]])
    rounded(pairs[["mean_diff_W", "sd_diff_W", "ci95_lo_W", "ci95_hi_W"]], [
        [23.11,2.41,20.58,25.64],[5.54,4.36,.96,10.12],[7.30,3.63,3.48,11.11],
        [41.82,3.81,37.81,45.82],[42.01,3.20,38.65,45.37],[49.33,5.58,43.48,55.19],
        [112.22,5.81,106.13,118.31],[16.04,2.56,13.36,18.73],[5.03,2.71,2.18,7.87],
        [-12.54,3.56,-16.28,-8.80],[-10.78,3.84,-14.81,-6.75],[23.74,2.80,20.80,26.67],
        [23.93,3.06,20.72,27.15],[31.25,4.86,26.15,36.36],[94.14,4.55,89.36,98.92]])
    assert pairs.wave_wins.tolist() == [6,5,6,6,6,6,6,6,6,0,0,6,6,6,6]
    assert pairs.p_wilcoxon_exact.tolist() == [1/32, 1/16] + [1/32]*13
    assert pairs.p_paired_t.gt(0).all() and pairs.p_Holm.notna().sum() == 7
    np.testing.assert_allclose(pairs.p_paired_t, [
        2.62e-6,.0265,.0044,1.34e-6,5.48e-7,3.90e-6,7.94e-8,2.12e-5,
        .0061,3.46e-4,9.98e-4,4.78e-6,7.20e-6,1.88e-5,5.66e-8], rtol=.008)
    np.testing.assert_allclose(pairs.p_Holm.dropna(),
                               [1.05e-5,.0265,.0088,6.70e-6,3.29e-6,1.17e-5,5.56e-7], rtol=.003)
    print("Table 4 and per-tide checks: 300 records, six wave clusters, 42 estimates.")
    print(pairs[["reference", "baseline", "mean_diff_W", "p_paired_t", "p_wilcoxon_exact",
                 "p_Holm"]].to_string(index=False, float_format=lambda v: f"{v:.8g}", na_rep="-"))
    return raw


def check_groups(raw):
    runs = table("matched_seed_results")
    winners = runs[runs.is_group_winner]
    for frame, expected in [
        (runs, [[264.26,63.91,7.35,2.70,56],[267.40,85.92,15.53,7.07,160]]),
        (winners, [[311.53,29.53,8.61,2.65,56],[319.08,13.97,10.75,3.19,0]])]:
        for family, targets in zip(MAIN[:2], expected):
            x = frame[frame.family == family]
            assert x.policy_id.nunique() == len(x) == (15 if frame is runs else 5)
            rounded([x.holdout_net_W.mean(), x.holdout_net_W.std(), x.holdout_out_W.mean(),
                     x.holdout_eta_out_pct.mean(), x.holdout_slips.sum()], targets)
    mlpc = winners[winners.family == MAIN[0]].sort_values("dev_pen_score_W")
    dc = winners[winners.family == MAIN[1]]
    compliant = dc[dc.holdout_eta_out_pct <= 5].sort_values("holdout_net_W")
    assert len(compliant) == 4
    for label, row in [(MAIN[0], mlpc.iloc[-1]), (MEDIAN, mlpc.iloc[2]),
                       (MAIN[1], dc[dc.policy_id == "G1-S3"].iloc[0]), (POST, compliant.iloc[-1])]:
        x = raw[raw.controller == label]
        np.testing.assert_allclose([x.net_W.mean(), x.groupby("wave").net_W.mean().std(),
                                    x.out_W.mean(), x.slips.sum()],
                                   [row.holdout_net_W, row.holdout_wave_sd_W,
                                    row.holdout_out_W, row.holdout_slips], atol=1e-7)
    print("Matched runs: both families, five groups each. Median and post-hoc comparison verified.")


def check_transfer():
    m = table("mooring_transfer")
    x = m[m.model != "Seabed supported"]
    assert x.n_complete.sum() == 270 and x.total_slips.sum() == 0
    values = x.pivot(index="model", columns="controller", values="mean_net_W")
    rounded(values.loc[["Axial 6 segments", "Planar 2 m", "Planar 12 m"], MAIN + ["GS-MaxP"]],
            [[346.14,316.76,300.69,293.65,294.55,228.75,336.87],
             [347.96,317.96,302.12,290.50,295.83,231.10,338.09],
             [343.31,313.31,298.76,287.61,288.43,232.93,328.52]])
    rounded(values.loc[["Vertical limit", "Axial 12 segments"], MAIN[:3]],
            [[347.23,317.69,301.85],[345.91,316.64,300.64]])
    rounded(m[m.model == "Seabed supported"].set_index("controller").loc[MAIN[:4]+["GS-MaxP"], "mean_net_W"],
            [340.46,317.34,298.66,298.52,334.89])
    h = summary("mooring_hysteresis")
    rounded([h[name]["cycle_hysteresis_J"] for name in
             ("Vertical limit","Seabed supported","Axial 6 segments","Planar 2 m","Planar 12 m")],
            [0.,0.,143.57,1389.18,2185.03])
    rice = table("cross_period_rice")
    paired = rice.pivot(index=["Tp_s", "wave"], columns="controller", values="net_W")
    assert paired.shape == (24, 2) and set(rice.wave) == set(WAVES)
    gain = paired["MLPC-SAC Rice"] - paired["MLPC-SAC fixed frequency"]
    assert gain.gt(0).all()
    cross = table("cross_period_summary").set_index(["tp_s", "controller"])
    for key, t in rice.groupby(["Tp_s","controller"]):
        row = cross.loc[key]
        np.testing.assert_allclose([t.net_W.mean(), t.net_W.std(), 100*t.out_W.sum()/t.in_W.sum()],
                                   [row.mean_net_W, row.sd_net_W, row.eta_out_pct], atol=1e-6)
        assert t.slips.sum() == row.total_slips == 0 and t.complete.all()
    print("Mooring: 270 matched runs. Rice: 24/24 positive. Gains (W):",
          gain.groupby(level=0).mean().round(3).to_dict())

def check_case_summaries():
    data = table("supporting_case_metrics")
    assert len(data) == 3480
    assert not data.duplicated(["suite","controller","scenario","Hs_m","Tp_s","screen","wave","tide_m"]).any()
    mappings = [
        ("mooring", "mooring_transfer", ["controller", "scenario"], {"model":"scenario"}),
        ("ablation", "safety_ablation", ["controller", "screen"], {}),
        ("off_design", "off_design_safety", ["controller","scenario","Hs_m","Tp_s","screen"], {}),
        ("sensitivity", "sensitivity", ["controller","scenario","Hs_m","Tp_s","screen"], {}),
        ("cross_period", "cross_period_summary", ["controller","Tp_s"], {"tp_s":"Tp_s"}),
        ("grid", "safety_candidate_grid", ["Hs_m","grid_points"], {})]
    for suite, name, keys, rename in mappings:
        cases = table("grid_case_metrics") if suite == "grid" else data[data.suite == suite]
        target = table(name).rename(columns={"name":"controller","safety_layer_on":"screen", **rename})
        if suite == "cross_period":
            target = target[~target.controller.str.startswith("MLPC-SAC")]
        expected = target.set_index(keys, verify_integrity=True).sort_index()
        g = cases.groupby(keys)
        calculated = g.agg(mean_net_W=("net_W","mean"), mean_out_W=("out_W","mean"),
                           mean_in_W=("in_W","mean"), n_complete=("complete","sum"),
                           mean_rewrite_pct=("override_pct","mean"), total_slips=("slips","sum"),
                           min_g_sync_J=("min_g_sync_J","min"), n_cases=("wave","size"),
                           sd_net_W=("net_W","std"))
        calculated["eta_out_pct"] = 100 * calculated.mean_out_W / calculated.mean_in_W
        if suite == "grid":
            for key in cases.columns:
                if key.startswith("shadow_"):
                    calculated[key] = g[key].max() if "max_gap" in key else g[key].sum()
                if key.startswith("select_"):
                    calculated[key] = g[key].max() if key == "select_max_ms" else g[key].mean()
        assert calculated.index.equals(expected.index), suite
        for col in calculated.columns.intersection(expected.columns):
            np.testing.assert_allclose(calculated[col], expected[col], rtol=1e-8, atol=1e-8,
                                       err_msg=f"{suite} {col}")
    w = table("passivity_case_metrics")
    assert len(w) == 30 and w.pct_win4p5s_positive.eq(100.).all()
    assert w.mean_Pabs_W.min() == summary("passivity_summary")["min_case_Pabs_W"]
    g = w.groupby("tide_m")
    target = table("passivity_by_tide").set_index("dh_m").sort_index()
    for col in target:
        actual = g[col].min() if col.startswith("min_") else g[col].mean()
        atol = .000501 if col == "mean_A_A" else 1e-9  # reported to a milliampere
        np.testing.assert_allclose(actual, target[col], rtol=0, atol=atol)
    print("Re-aggregated 3480 supporting cases, 162 grid runs and 30 passivity summaries.")


def check_screen():
    ab = table("safety_ablation")
    grid = table("safety_candidate_grid")
    assert len(ab) == 16 and ab.n_complete.eq(30).all()
    assert ab.mean_abs_W.isna().equals(ab.name.eq("OFD"))
    pairs = ab.pivot(index="name", columns="safety_layer_on", values="mean_net_W")
    rounded(pairs.loc[MAIN + ["GS-MaxP", "GS-MLPC"]].values[:, ::-1],
            [[340.43,340.37],[317.32,317.61],[298.61,299.07],[298.42,298.31],
             [291.12,288.07],[228.21,228.28],[334.89,332.77],[333.13,331.78]])
    shadow = grid[grid.shadow_audit].sum(numeric_only=True)
    assert shadow.shadow_triggered_ticks == 14048 and shadow.shadow_fallback11_ticks == 653
    assert shadow.shadow_fallback11_but_101_feasible == 0
    assert shadow.shadow_eligible11_ticks == 13395 and shadow.shadow_better_closest_101_ticks == 2
    high = grid[grid.Hs_m == 1.76].sort_values("grid_points")
    rounded(high.select_p99_ms, [.039,.146,.343], 3)
    assert high.total_slips.tolist() == [161,223,293] and high.n_complete.tolist() == [9,9,8]
    assert grid[grid.Hs_m == 1.54].sort_values("grid_points").total_slips.tolist() == [47,38,76]
    rounded(grid[grid.Hs_m == 1.1].sort_values("grid_points").mean_net_W, [340.43,340.38,340.38])
    stress = table("steep_wave_safety").sort_values(["Tp_s","Hs_m","safety_layer_on"])
    assert stress.full_slips.tolist() == [53,0,974,537,56,47,353,161,328,376,60,0]
    assert stress.matched_slips.dropna().tolist() == [56,47,353,156,286,323]
    off = table("off_design_safety")
    assert len(off) == 48 and off.tide_set.nunique() == 3
    pert = off[off.scenario != "Wave sweep"]
    assert pert[pert.Hs_m == 1.1].total_slips.sum() == 0
    high = pert[pert.Hs_m == 1.54]
    assert sorted(high.total_slips) == [12,41,46,46,46,46,46,48,48,63,85,136]
    print("Safety: eight pairs, 14048 triggers, 653 empty, 2/13395 closer."
          " At 1.76 m: 353 -> 156 matched, 161 over observed full runs.")


def check_supplements():
    a = table("sensitivity")
    basic = a.scenario == "Basic sensor perturbation"
    assert a[~basic].n_cases.sum() == 1710 and a[~basic].scenario.nunique() == 27
    x = a[a.name == MAIN[0]].set_index("scenario")
    assert x.loc["Combined harsh sensing", "encoder_noise_sd_mm"] == .50
    assert x.loc["Encoder noise", "encoder_noise_sd_mm"] == 1.
    rounded(x.loc[["Battery 44 V", "Basic sensor perturbation", "Encoder noise",
                   "Combined harsh sensing"], "mean_net_W"], [226.45,340.12,339.06,338.71])
    b = table("backflow_threshold")
    valid = b[(b.eta_out_pct <= 5) & (b.slips == 0)]
    rounded(valid.groupby("controller").net_W.max().loc[["DC-SAC","IMM-MPC","GS-MLPC","GS-MaxP","MLPC-SAC"]],
            [317.32,287.93,333.13,334.89,340.43])
    ablate = table("table3_ablations")
    assert ablate.slips.tolist() == [0,0,0,0,0,238,0,1549]
    rounded(ablate.mean_net_W, [340.43,340.37,334.89,211.15,291.10,245.30,317.32,48.19])
    assert set(table("baseline_tuning").controller) == set(MAIN + ["GS-MaxP","GS-MLPC"]) - {
        "Constrained DC-SAC"} | {"DC-SAC"}
    runtime = summary("runtime_summary")
    assert len(runtime["training_minutes"]) == 3 and len(runtime["latency_ms"]) == 6
    t = table("passivity_by_tide")
    s = summary("passivity_summary")
    windows = s["n_cases"] * (290 * 100 - 450 + 1)
    assert windows == s["total_4p5s_windows"] == s["positive_4p5s_windows"] == 856530
    assert t.pct_win4p5s_positive.eq(100).all()
    rounded([t.mean_Pabs_W.mean(), t.min_win4p5s_Pabs_W.min(), s["min_case_Pabs_W"],
             s["p01_4p5s_window_Pabs_W"], s["p05_4p5s_window_Pabs_W"],
             s["dA_20ms_median_A"]], [361.18,.94,279.82,17.06,57.58,.39])
    rounded([s["dDelta_20ms_median_deg"],s["dDelta_20ms_p95_deg"],
             s["dDelta_20ms_p99_deg"],s["delta_energy_below_1p0Hz_pct"]], [.7,27.4,95.7,68.3], 1)
    probe = summary("gru_probe_summary")
    folds = table("gru_probe_folds")
    for key, target in [("gru_hidden_128",95.78),("single_frame_15",84.89)]:
        g = folds[folds.feature == key]
        assert len(g) == 6 and set(g.wave) == set(WAVES) and g.n_test.sum() == probe[key]["n_samples"]
        assert probe[key]["pooled_bal_acc_pct"] == target
        assert abs(g.bal_acc_pct.mean() - probe[key]["fold_mean_bal_acc_pct"]) < .01
        assert abs(g.bal_acc_pct.std() - probe[key]["fold_sd_bal_acc_pct"]) < .01
    gru = probe["gru_hidden_128"]
    assert round(gru["pooled_pearson_r"], 3) == .954 and gru["pooled_rmse_m"] == .0232
    print("Aggregate checks: 1710 perturbations plus basic sensing, 856530 positive windows,"
          " GRU/single frame 95.78/84.89%, tuning, latency and backflow OK.")


if __name__ == "__main__":
    check_groups(check_nominal())
    check_case_summaries()
    check_transfer()
    check_screen()
    check_supplements()
