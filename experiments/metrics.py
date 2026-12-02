"""
experiments/metrics.py

Aggregation and statistics for the PPO vs PID comparison.

* Means are reported with sample standard deviation and a 95 % confidence
  interval from the t-distribution (mean +/- t_{0.975,n-1} * s / sqrt(n)).
* Success / collision rates use the Wilson score interval (better than the
  normal approximation for rates near 0 or 1 with small n).
* Paired tests (both controllers ran the SAME seeds = same initial state and gusts):
    - success:  exact McNemar test (binomial test on discordant pairs)
    - impact speed / position error: Wilcoxon signed-rank test on pairs where both
      controllers made contact (no normality assumption).
  Per-scenario p-values are reported raw AND Holm-Bonferroni adjusted across scenarios.
* Headline (pooled) numbers: the same 50 seeds are reused in every scenario, so pooled
  episodes are NOT independent. Their confidence intervals therefore come from a
  CLUSTER BOOTSTRAP that resamples seed IDs (each resampled seed brings all of its
  scenarios with it), 2000 resamples, percentile intervals.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

IMPACT_COLS = ["lateral_impact_speed", "longitudinal_impact_speed", "resultant_impact_speed", "fender_energy_kJ"]


def mean_ci(x) -> tuple[float, float, float, int]:
    """(mean, std, half-width of 95 % CI, n) ignoring NaN."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return (math.nan, math.nan, math.nan, 0)
    if n == 1:
        return (float(x[0]), 0.0, math.nan, 1)
    s = float(np.std(x, ddof=1))
    h = float(stats.t.ppf(0.975, n - 1) * s / math.sqrt(n))
    return (float(np.mean(x)), s, h, n)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (scenario, controller)."""
    rows = []
    for (sid, ctrl), g in df.groupby(["scenario", "controller"], sort=False):
        n = len(g)
        k = int(g["success"].sum())
        kc = int(g["collision"].sum())
        contact = g[g["outcome"].isin(["success", "hard_contact"])]
        succ = g[g["success"]]
        row = {"scenario": sid, "label": g["label"].iloc[0], "group": g["group"].iloc[0], "controller": ctrl,
               "episodes": n, "success_rate": k / n, "success_ci_low": wilson(k, n)[0], "success_ci_high": wilson(k, n)[1],
               "collision_rate": kc / n, "timeout_rate": float((g["outcome"] == "timeout").mean()),
               "out_of_bounds_rate": float((g["outcome"] == "out_of_bounds").mean()), "n_contacts": len(contact),
               "n_no_contact": n - len(contact)}
        for col in IMPACT_COLS:
            m, s, h, nn = mean_ci(contact[col])
            row.update({f"{col}_mean": m, f"{col}_std": s, f"{col}_ci": h})
        for col, src in (("position_error_success", succ["position_error"].abs()),
                         ("heading_error_deg_success", np.degrees(succ["heading_error"].abs())),
                         ("final_position_error", g["final_position_error"]),
                         ("time_to_berth", succ["time"]), ("max_speed", g["max_speed"]),
                         ("control_effort", g["control_effort"])):
            m, s, h, nn = mean_ci(src)
            row.update({f"{col}_mean": m, f"{col}_std": s, f"{col}_ci": h})
        rows.append(row)
    return pd.DataFrame(rows)


def improvement(pid_value: float, ppo_value: float) -> float:
    """Improvement % = (PID - PPO) / PID * 100 (positive = PPO lower = better)."""
    if not np.isfinite(pid_value) or pid_value == 0 or not np.isfinite(ppo_value):
        return math.nan
    return (pid_value - ppo_value) / pid_value * 100.0


def paired_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sid, g in df.groupby("scenario", sort=False):
        a = g[g["controller"] == "PPO"].set_index("seed")
        b = g[g["controller"] == "PID"].set_index("seed")
        seeds = a.index.intersection(b.index)
        a, b = a.loc[seeds], b.loc[seeds]
        # McNemar exact: discordant pairs
        n01 = int(((~a["success"]) & b["success"]).sum())   # PID ok, PPO not
        n10 = int((a["success"] & ~b["success"]).sum())     # PPO ok, PID not
        p_mc = stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 > 0 else 1.0
        both = a["outcome"].isin(["success", "hard_contact"]) & b["outcome"].isin(["success", "hard_contact"])
        row = {"scenario": sid, "pairs": len(seeds), "ppo_only_success": n10, "pid_only_success": n01,
               "mcnemar_p": float(p_mc), "pairs_both_contact": int(both.sum())}
        for col in ("resultant_impact_speed", "lateral_impact_speed"):
            if both.sum() >= 6:
                d = a.loc[both, col] - b.loc[both, col]
                row[f"{col}_median_diff_ppo_minus_pid"] = float(np.median(d))
                row[f"{col}_wilcoxon_p"] = float(stats.wilcoxon(a.loc[both, col], b.loc[both, col]).pvalue) \
                    if np.any(d != 0) else 1.0
            else:
                row[f"{col}_median_diff_ppo_minus_pid"] = math.nan
                row[f"{col}_wilcoxon_p"] = math.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    if len(out):
        out["mcnemar_p_holm"] = holm(out["mcnemar_p"].to_numpy())
    return out


def holm(pvalues) -> list:
    """Holm-Bonferroni adjusted p-values (controls family-wise error rate)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def cluster_bootstrap(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """95 % percentile CIs for pooled headline statistics, resampling seed IDs.

    Statistics: success rate per controller, paired success difference (PPO - PID),
    mean impact speed over contacts per controller, and the impact-speed improvement
    % = (PID - PPO) / PID * 100.
    """
    rng = np.random.default_rng(seed)
    seeds = np.array(sorted(df["seed"].unique()))
    by_seed = {s: g for s, g in df.groupby("seed")}

    def stats_of(d: pd.DataFrame) -> dict:
        out = {}
        for c in ("PPO", "PID"):
            g = d[d["controller"] == c]
            contact = g[g["outcome"].isin(["success", "hard_contact"])]
            succ = g[g["success"]]
            out[f"{c}_success"] = float(g["success"].mean())
            out[f"{c}_collision"] = float(g["collision"].mean())
            out[f"{c}_impact"] = float(contact["resultant_impact_speed"].mean()) if len(contact) else math.nan
            out[f"{c}_energy"] = float(contact["fender_energy_kJ"].mean()) if len(contact) and "fender_energy_kJ" in contact else math.nan
            out[f"{c}_impact_success"] = float(succ["resultant_impact_speed"].mean()) if len(succ) else math.nan
            out[f"{c}_poserr_success"] = float(succ["position_error"].abs().mean()) if len(succ) else math.nan
            out[f"{c}_time_success"] = float(succ["time"].mean()) if len(succ) else math.nan
        out["success_diff"] = out["PPO_success"] - out["PID_success"]
        out["impact_improvement_pct"] = improvement(out["PID_impact"], out["PPO_impact"])
        return out

    point = stats_of(df)
    samples = {k: [] for k in point}
    for _ in range(n_boot):
        pick = rng.choice(seeds, size=len(seeds), replace=True)
        d = pd.concat([by_seed[s] for s in pick], ignore_index=True)
        for k, v in stats_of(d).items():
            samples[k].append(v)
    return {k: {"point": point[k], "ci_low": float(np.nanpercentile(samples[k], 2.5)),
                "ci_high": float(np.nanpercentile(samples[k], 97.5))} for k in point}


def failure_modes(df: pd.DataFrame) -> pd.DataFrame:
    """Count outcomes, and which envelope criteria were violated in collisions."""
    rows = []
    for (grp, ctrl), g in df.groupby(["group", "controller"], sort=False):
        row = {"group": grp, "controller": ctrl, "episodes": len(g)}
        for o in ("success", "hard_contact", "timeout", "out_of_bounds", "sim_error"):
            row[o] = int((g["outcome"] == o).sum())
        hc = g[g["outcome"] == "hard_contact"]
        for v in ("position", "heading", "lateral_speed", "longitudinal_speed", "yaw_rate"):
            row[f"violated_{v}"] = int(hc["violations"].fillna("").str.contains(v).sum()) if "violations" in hc else 0
        rows.append(row)
    return pd.DataFrame(rows)
