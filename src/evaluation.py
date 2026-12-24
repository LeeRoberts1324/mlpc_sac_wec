"""Cluster by wave before inference. Rebuild the nominal tables from individual cases."""
import numpy as np
import pandas as pd
from scipy import stats

from src.config import ROOT

RESULTS = ROOT / "results"
MAIN = ["MLPC-SAC", "Constrained DC-SAC", "Linear RC", "IMM-MPC", "Fixed MLPC", "OFD"]
MEDIAN = "Median MLPC-SAC"
POST = "Highest-power compliant DC-SAC"
PRIMARY = [MAIN[1], "GS-MaxP", "GS-MLPC", *MAIN[2:]]
TIDES = [0., -0.05, -0.15, -0.25, -0.40]
WAVES = ["Wave " + str(i) for i in range(1, 7)]


def table(name):
    return pd.read_csv(RESULTS / (name + ".csv"), float_precision="round_trip")


def interval(values):
    x = np.asarray(values, dtype=float)
    assert x.shape == (6,) and np.isfinite(x).all()
    mu, sd = x.mean(), x.std(ddof=1)
    half = stats.t.ppf(.975, len(x) - 1) * sd / np.sqrt(len(x))
    return mu, sd, mu - half, mu + half


def holm(p_values):
    p = np.asarray(p_values)
    idx = np.argsort(p)
    adjusted = np.empty_like(p, dtype=float)
    adjusted[idx] = np.minimum(1., np.maximum.accumulate(p[idx] * np.arange(len(p), 0, -1)))
    return adjusted


def nominal_tables(cases):
    data = cases.set_index(["wave", "tide_m", "controller"], verify_integrity=True)
    expected = pd.MultiIndex.from_product([WAVES, TIDES, [MAIN[0], MEDIAN, *PRIMARY, POST]])
    assert data.index.difference(expected).empty and expected.difference(data.index).empty
    assert cases.complete.all() and cases.notna().all().all()
    np.testing.assert_allclose(cases.net_W, cases.in_W - cases.out_W, rtol=0, atol=1e-3)
    per_tide = []
    scopes = [(f"{h:.2f} m", [h]) for h in TIDES] + [
        ("unseen", [TIDES[1], TIDES[3]]), ("all", TIDES)]
    for scope, tides in scopes:
        subset = cases[cases.tide_m.isin(tides)]
        for name in MAIN:
            a = subset[subset.controller == name]
            avg = a.groupby("wave")[["net_W", "out_W"]].mean()
            net, sd, lo, hi = interval(avg.net_W)
            out, out_sd, _, _ = interval(avg.out_W)
            per_tide.append(dict(scope=scope, controller=name, n_waves=len(avg),
                                 mean_net_W=net, sd_net_W=sd, ci95_lo_W=lo, ci95_hi_W=hi,
                                 mean_out_W=out, sd_out_W=out_sd, slips=a.slips.sum()))

    net = data.net_W.unstack("controller")
    out = data.out_W.unstack("controller")
    pairs = []
    for ref in [MAIN[0], MEDIAN]:
        for other in PRIMARY + ([POST] if ref == MAIN[0] else []):
            diff = net[ref] - net[other]
            waves = diff.groupby(level="wave").mean()
            mu, sd, lo, hi = interval(waves)
            dout = (out[ref] - out[other]).groupby(level="wave").mean()
            om, _, ol, oh = interval(dout)
            pairs.append(dict(reference=ref, baseline=other, ref_net_W=net[ref].mean(),
                              base_net_W=net[other].mean(), mean_diff_W=mu, sd_diff_W=sd,
                              rel_gain_pct=100 * mu / net[other].mean(),
                              ci95_lo_W=lo, ci95_hi_W=hi,
                              p_paired_t=stats.ttest_1samp(waves, 0.).pvalue,
                              p_wilcoxon_exact=stats.wilcoxon(waves, method="exact").pvalue,
                              wave_wins=int((waves > 0).sum()), case_wins=int((diff > 0).sum()),
                              mean_diff_out_W=om, out_ci95_lo_W=ol, out_ci95_hi_W=oh,
                              **{f"diff_wave_{i}_W": x for i, x in enumerate(waves, 1)}))
    df = pd.DataFrame(pairs)
    primary = (df.reference == MAIN[0]) & df.baseline.isin(PRIMARY)
    assert primary.sum() == 7
    df.loc[primary, "p_Holm"] = holm(df.loc[primary, "p_paired_t"])
    return pd.DataFrame(per_tide), df
