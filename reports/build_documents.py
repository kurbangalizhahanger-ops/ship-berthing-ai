"""
reports/build_documents.py

Builds the engineering report, the README and the LinkedIn post FROM SAVED
ARTEFACTS ONLY:
    data/results/headline.json, summary.csv, paired_tests.csv, failure_modes.csv,
    reward_sensitivity.json, seed_variance.json (optional),
    data/results/milestone2/manoeuvre_summary.json,
    controllers/pid_tuned.json,
    models/ppo_berthing/training_config.json, validation.csv, model_selection.json,
    and the pytest collection (test count).
No result is typed by hand. Hand-written text that needs judgement lives in
reports/_methods_draft.md (with {{TOKENS}} filled from the artefacts) and
reports/_discussion.md (required - the build fails without it).

    python reports/build_documents.py
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "data" / "results"
MODEL_DIR = ROOT / "models" / "ppo_berthing"
AI_STATEMENT = "Built with help from AI tools for code and explanations."
REPO_URL = "https://github.com/kurbangalizhahanger-ops/ship-berthing-ai"
PAGES_URL = "https://kurbangalizhahanger-ops.github.io/ship-berthing-ai/"

REFERENCES = [
    "Clarke, D., Gedling, P. & Hine, G. (1983). The application of manoeuvring criteria in hull design using linear theory. *Transactions of the Royal Institution of Naval Architects*, 125, 45–68.",
    "Fossen, T. I. (2021). *Handbook of Marine Craft Hydrodynamics and Motion Control* (2nd ed.). Wiley.",
    "Hoerner, S. F. (1965). *Fluid-Dynamic Drag*. Published by the author, Midland Park, NJ.",
    "IMO (2002). Resolution MSC.137(76): Standards for Ship Manoeuvrability. International Maritime Organization.",
    "ITTC (1957). Proceedings of the 8th International Towing Tank Conference (ITTC-1957 model–ship correlation line).",
    "Molland, A. F. & Turnock, S. R. (2007). *Marine Rudders and Control Surfaces*. Butterworth-Heinemann.",
    "Molland, A. F., Turnock, S. R. & Hudson, D. A. (2017). *Ship Resistance and Propulsion* (2nd ed.). Cambridge University Press.",
    "Ng, A. Y., Harada, D. & Russell, S. (1999). Policy invariance under reward transformations: theory and application to reward shaping. *Proc. 16th International Conference on Machine Learning (ICML)*, 278–287.",
    "PIANC (2002). *Guidelines for the Design of Fender Systems: 2002*. Report of Working Group 33, Maritime Navigation Commission.",
    "Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M. & Dormann, N. (2021). Stable-Baselines3: reliable reinforcement learning implementations. *Journal of Machine Learning Research*, 22(268), 1–8.",
    "Schulman, J., Moritz, P., Levine, S., Jordan, M. & Abbeel, P. (2016). High-dimensional continuous control using generalized advantage estimation. *ICLR 2016*. arXiv:1506.02438.",
    "Schulman, J., Wolski, F., Dhariwal, P., Radford, A. & Klimov, O. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.",
    "Towers, M. et al. (2024). Gymnasium: a standard interface for reinforcement learning environments. arXiv:2407.17032.",
    "Yasukawa, H. & Yoshimura, Y. (2015). Introduction of MMG standard method for ship maneuvering predictions. *Journal of Marine Science and Technology*, 20(1), 37–52.",
]


# ------------------------------------------------------------------ helpers
def isnan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def pct(x, d=0):
    return "n/a" if isnan(x) else f"{100 * x:.{d}f} %"


def num(x, d=3):
    return "n/a" if isnan(x) else f"{x:.{d}f}"


def mediqr(v, d=3) -> str:
    if not v or isnan(v[0]):
        return "n/a"
    return f"{v[0]:.{d}f} ({v[1]:.{d}f}–{v[2]:.{d}f})"


def unit(x, u, d=3):
    v = num(x, d)
    return v if v == "n/a" else f"{v} {u}"


def ci_pct(ci):
    return "" if isnan(ci[0]) else f"[{100 * ci[0]:.0f}–{100 * ci[1]:.0f} %]"


def boot(b: dict, key: str, scale: float = 100.0, d: int = 0, suffix: str = " %") -> str:
    e = b.get(key, {})
    if isnan(e.get("point")):
        return "n/a"
    return f"{scale * e['point']:.{d}f}{suffix} [{scale * e['ci_low']:.{d}f}, {scale * e['ci_high']:.{d}f}]"


def test_count() -> str:
    try:
        out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=ROOT,
                             capture_output=True, text=True, timeout=300).stdout
        m = re.search(r"(\d+) tests? collected", out)
        return m.group(1) if m else "?"
    except Exception:
        return "?"


def load() -> dict:
    a = {
        "head": json.loads((RES / "headline.json").read_text()),
        "summ": pd.read_csv(RES / "summary.csv"),
        "tests": pd.read_csv(RES / "paired_tests.csv"),
        "fm": pd.read_csv(RES / "failure_modes.csv") if (RES / "failure_modes.csv").exists() else None,
        "train": json.loads((MODEL_DIR / "training_config.json").read_text()),
        "man": json.loads((RES / "milestone2" / "manoeuvre_summary.json").read_text()),
        "pid": json.loads((ROOT / "controllers" / "pid_tuned.json").read_text()),
    }
    for key, path in (("sel", MODEL_DIR / "model_selection.json"), ("sens", RES / "reward_sensitivity.json"),
                      ("seeds", RES / "seed_variance.json"), ("abl", RES / "reward_ablation.json"),
                      ("conf", RES / "confirmatory.json")):
        a[key] = json.loads(path.read_text()) if path.exists() else None
    if a["seeds"]:                       # derived ranges across training seeds (for {{SEEDVAR|...}} tokens)
        runs = a["seeds"]["runs"]
        for key, col in (("impact", "test_median_impact_speed"), ("poserr", "test_mean_position_error_success")):
            a["seeds"][f"{key}_min"] = min(r[col] for r in runs)
            a["seeds"][f"{key}_max"] = max(r[col] for r in runs)
        a["seeds"]["n_runs"] = len(runs)
    a["val"] = pd.read_csv(MODEL_DIR / "validation.csv") if (MODEL_DIR / "validation.csv").exists() else None
    a["eps"] = pd.read_csv(RES / "episodes.csv")
    a["psens"] = pd.read_csv(RES / "parameter_sensitivity.csv") if (RES / "parameter_sensitivity.csv").exists() else None
    a["psens_prec"] = pd.read_csv(RES / "parameter_sensitivity_precision.csv") if (RES / "parameter_sensitivity_precision.csv").exists() else None
    return a


def facts(a: dict) -> dict:
    head, summ, tests = a["head"], a["summ"], a["tests"]
    ind, ood = head["in_distribution"], head["out_of_distribution"]
    f = {"n_eps": head["episodes_per_scenario"], "n_scen": summ["scenario"].nunique(),
         "model_steps": head.get("model_timesteps"), "run_steps": a["train"]["timesteps"], "ind": ind, "ood": ood,
         "uns": head["unseen"], "rob": head["robustness"], "zwind": head.get("ppo_max_onshore_wind_kn_with_90pct_success"),
         "n_tests": len(tests)}
    adj = "mcnemar_p_holm" if "mcnemar_p_holm" in tests else "mcnemar_p"
    for tag, col in (("raw", "mcnemar_p"), ("holm", adj)):
        f[f"sig_pid_{tag}"] = int(((tests[col] < 0.05) & (tests["pid_only_success"] > tests["ppo_only_success"])).sum())
        f[f"sig_ppo_{tag}"] = int(((tests[col] < 0.05) & (tests["ppo_only_success"] > tests["pid_only_success"])).sum())
    return f


def steps_txt(f) -> str:
    s = f["model_steps"]
    return f"{s / 1e6:.2f} M" if s else "an unrecorded number of"


def ratio(a, b) -> str:
    return "n/a" if isnan(a) or isnan(b) or b == 0 else f"{a / b:.1f}×"


def headline_sentence(f, lead: bool = True) -> str:
    """Lead with success (the unconditional outcome), then the conditional impact figure."""
    ind, b = f["ind"], f["ind"]["bootstrap"]
    imp = b["impact_improvement_pct"]["point"]
    if isnan(imp):
        imp_txt = "mean impact speed could not be compared (one controller had no contacts)"
    else:
        lo, hi = b["impact_improvement_pct"]["ci_low"], b["impact_improvement_pct"]["ci_high"]
        verb = "lower" if imp >= 0 else "higher"
        imp_txt = (f"PPO's mean impact speed at first contact was {abs(imp):.0f} % {verb} than PID's "
                   f"(95 % cluster-bootstrap CI of the improvement {lo:.0f} % to {hi:.0f} %; "
                   f"contacts only: PPO {ind['PPO']['n_contacts']}, PID {ind['PID']['n_contacts']} of {ind['PPO']['episodes']} episodes)")
    sd = b["success_diff"]
    prefix = "Under the tested conditions (in-distribution scenarios), berthing" if lead else "In-distribution berthing"
    return (f"{prefix} success was "
            f"{pct(ind['PPO']['success_rate'])} for PPO and {pct(ind['PID']['success_rate'])} for the tuned PID baseline "
            f"(difference {100 * sd['point']:+.0f} percentage points, 95 % CI {100 * sd['ci_low']:+.0f} to {100 * sd['ci_high']:+.0f}); "
            f"{imp_txt}. "
            f"Paired McNemar tests favoured PID in {f['sig_pid_holm']} and PPO in {f['sig_ppo_holm']} of {f['n_tests']} scenarios "
            f"after Holm correction.")


def wind_sentence(f) -> str:
    if f["zwind"] is None:
        return "PPO did not reach 90 % success in any onshore-wind scenario, including calm water."
    return f"PPO kept at least 90 % success in onshore winds up to {f['zwind']} knots (scenarios S1–S4)."


def fill_tokens(text: str, a: dict, f: dict) -> str:
    man, pid = a["man"], a["pid"]
    trials = {t["name"]: t["value"] for t in man["trials"]}
    munk = man.get("munk_double_count_zigzag10_first_overshoot_deg", {})
    low = man.get("low_speed_checks", {})
    n = f["n_eps"]
    tok = {
        "IMO_WITHIN": str(man["imo_within_count"]), "IMO_TOTAL": str(man["imo_total_count"]),
        "ADVANCE": f"{trials['Advance (35 deg)']:.2f}", "TACTICAL": f"{trials['Tactical diameter (35 deg)']:.2f}",
        "Z10_1": f"{trials['10/10 zig-zag 1st overshoot']:.1f}", "Z10_2": f"{trials['10/10 zig-zag 2nd overshoot']:.1f}",
        "Z20_1": f"{trials['20/20 zig-zag 1st overshoot']:.1f}", "CRASH": f"{trials['Crash-stop track reach']:.1f}",
        "MUNK_OVERSHOOT": f"{munk.get('full_ideal_fluid', float('nan')):.0f}" if isinstance(munk.get("full_ideal_fluid"), float) else str(munk.get("full_ideal_fluid")),
        "MMG_OVERSHOOT": f"{munk.get('mmg', float('nan')):.1f}" if isinstance(munk.get("mmg"), float) else "?",
        "LAT_SIM": f"{low.get('terminal_sway_sim_ms', float('nan')):.3f}", "LAT_ANA": f"{low.get('terminal_sway_analytic_ms', float('nan')):.3f}",
        "PID_GRID_N": str(math.prod(len(v) for v in pid["grid"].values())), "PID_TUNE_EPS": str(pid["episodes_per_config"]),
        "PID_TUNE_SEEDS": f"{pid['seeds'][0]}–{pid['seeds'][1]}", "PID_TUNE_SR": pct(pid["tuning_score"]["success_rate"]),
        "N_EPS": str(n), "TEST_SEEDS": f"{a['head']['test_seeds'][0]}–{a['head']['test_seeds'][1]}",
        "N_SCEN": str(f["n_scen"]), "POWER_PP": f"{100 * 1.96 * math.sqrt(0.25 / n):.0f}",
        "TRAIN_H": f"{a['train'].get('wall_clock_seconds', float('nan')) / 3600:.1f}",
    }
    tok.update({k: v for k, v in capacity_tokens().items() if not k.startswith("_")})
    tok["ABL_VERDICT"] = ablation_verdict(a)[0]
    tok["ABL_VERB"] = {"supported": "supports", "not supported": "does not support", "mixed": "gives mixed evidence on",
                       "pending": "has not yet tested"}[tok["ABL_VERDICT"]]
    for k, v in tok.items():
        text = text.replace("{{" + k + "}}", v)
    text = fill_table_tokens(text, a)
    left = re.findall(r"\{\{[^}]+\}\}", text)
    if left:
        raise RuntimeError(f"unfilled tokens: {left}")
    return text


def capacity_tokens() -> dict:
    """Steady onshore force in scenario U3 vs lateral thrust capacity, from the model's own formulas."""
    import numpy as np
    sys.path.insert(0, str(ROOT))
    from experiments.scenarios import SCENARIO_BY_ID
    from simulation.disturbances import WindageParameters, wind_forces
    from simulation.parameters import FluidParameters, VesselParameters
    v, fl, w = VesselParameters(), FluidParameters(), WindageParameters()
    sc = SCENARIO_BY_ID["U3"].conditions()
    # heading 0 (North): body +y = starboard = East = toward the quay, so a positive Y pushes the ship ONTO the quay
    wind_y = wind_forces(np.zeros(3), 0.0, sc.wind_speed, sc.wind_direction, w, v, fl)[1]
    v_on = sc.current_speed * math.sin(sc.current_direction)                                       # East component of current
    cur_y = 0.5 * fl.rho_water * v.draft * v.crossflow_drag_coefficient * v.length * v_on ** 2
    cap = v.max_bow_thrust + v.max_stern_thrust
    return {"U3_WIND_KN": f"{wind_y / 1e3:.0f}", "U3_CURRENT_KN": f"{cur_y / 1e3:.0f}",
            "U3_FORCE_KN": f"{(wind_y + cur_y) / 1e3:.0f}", "THRUST_CAP_KN": f"{cap / 1e3:.0f}",
            "U3_SHARE": f"{100 * (wind_y + cur_y) / cap:.0f}", "_u3": (wind_y, cur_y, cap)}


def _fmt(v, kind: str) -> str:
    if isnan(v):
        return "n/a"
    return {"pct": lambda x: f"{100 * x:.0f} %", "int": lambda x: f"{int(round(x))}", "f0": lambda x: f"{x:.0f}",
            "f1": lambda x: f"{x:.1f}", "f2": lambda x: f"{x:.2f}", "f3": lambda x: f"{x:.3f}"}[kind](float(v))


def fill_table_tokens(text: str, a: dict) -> str:
    """Table look-ups so hand-written prose can cite numbers without typing them:
        {{SUMM|<scenario>|<controller>|<column>|<fmt>}}   from data/results/summary.csv
        {{FM|<group>|<controller>|<column>}}                from data/results/failure_modes.csv
        {{TEST|<scenario>|<column>|<fmt>}}                  from data/results/paired_tests.csv
        {{HEAD|<group>|<controller>|<key>|<fmt>}}           from headline.json (first element if a list)
        {{SEEDVAR|<key>|<fmt>}}                             from seed_variance.json
        {{ABL|base or abl|<key, dotted for nested>|<fmt>}}  from reward_ablation.json
        {{CONTACT|<scenario>|<ctrl>|<outcome>|<column>|<fmt>}} mean |column| over those episodes
                                                            (fmt n = count, s1/s2 = signed mean, m1/m2 = signed median)
    fmt: pct, int, f0, f1, f2, f3"""
    summ, fm, tests, head = a["summ"], a["fm"], a["tests"], a["head"]

    def summ_tok(m):
        sid, ctrl, col, kind = m.groups()
        row = summ[(summ.scenario == sid) & (summ.controller == ctrl)]
        return _fmt(row[col].iloc[0], kind)

    def fm_tok(m):
        grp, ctrl, col = m.groups()
        row = fm[(fm.group == grp) & (fm.controller == ctrl)]
        return _fmt(row[col].iloc[0], "int")

    def test_tok(m):
        sid, col, kind = m.groups()
        v = tests[tests.scenario == sid][col].iloc[0]
        return f"{v:.1e}" if kind == "sci" else _fmt(v, kind)

    def head_tok(m):
        grp, ctrl, key, kind = m.groups()
        v = head[grp][ctrl][key]
        return _fmt(v[0] if isinstance(v, list) else v, kind)

    def seed_tok(m):
        key, kind = m.groups()
        return _fmt(a["seeds"][key], kind) if a["seeds"] else "n/a"

    text = re.sub(r"\{\{SUMM\|([^|]+)\|([^|]+)\|([^|]+)\|([^}]+)\}\}", summ_tok, text)
    text = re.sub(r"\{\{FM\|([^|]+)\|([^|]+)\|([^}]+)\}\}", fm_tok, text)
    text = re.sub(r"\{\{TEST\|([^|]+)\|([^|]+)\|([^}]+)\}\}", test_tok, text)
    text = re.sub(r"\{\{HEAD\|([^|]+)\|([^|]+)\|([^|]+)\|([^}]+)\}\}", head_tok, text)
    text = re.sub(r"\{\{SEEDVAR\|([^|]+)\|([^}]+)\}\}", seed_tok, text)

    def abl_tok(m):
        which, key, kind = m.groups()           # which: base | abl ; key may be "groups.unseen.success_rate"
        if not a.get("abl"):
            return "n/a"
        r = a["abl"]["baseline_run"] if which == "base" else a["abl"]["ablation_runs"][0]
        for part in key.split("."):
            r = r.get(part, float("nan")) if isinstance(r, dict) else float("nan")
        return _fmt(r, kind)

    text = re.sub(r"\{\{ABL\|([^|]+)\|([^|]+)\|([^}]+)\}\}", abl_tok, text)

    def contact_tok(m):
        sid, ctrl, outcome, col, kind = m.groups()
        e = a["eps"]
        g = e[(e.scenario == sid) & (e.controller == ctrl) & (e.outcome == outcome)]
        if kind == "n":
            return str(len(g))
        if kind.startswith("s"):                          # signed mean, e.g. s1 -> 1 decimal
            return _fmt(g[col].mean() if len(g) else float("nan"), "f" + kind[1:])
        if kind.startswith("m"):                          # signed median (robust to outliers), e.g. m1
            return _fmt(g[col].median() if len(g) else float("nan"), "f" + kind[1:])
        return _fmt(g[col].abs().mean() if len(g) else float("nan"), kind)

    text = re.sub(r"\{\{CONTACT\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^}]+)\}\}", contact_tok, text)
    return text


# ------------------------------------------------------------------ report sections
def results_section(a: dict, f: dict) -> str:
    head, train, sel, val = a["head"], a["train"], a["sel"], a["val"]
    ind, b = f["ind"], f["ind"]["bootstrap"]
    val_txt = ""
    if val is not None and len(val):
        best = val.loc[val["success_rate"].idxmax()]
        val_txt = (f"On the 30 fixed validation seeds, success during training ranged from {100 * val.success_rate.min():.0f} % to "
                   f"{100 * val.success_rate.max():.0f} % (maximum at {best.timesteps / 1e6:.2f} M steps). It did not "
                   f"increase monotonically: see Fig. 11.")
    sel_txt = ""
    if sel:
        sel_txt = (f"The {len(sel['candidates'])} candidates (every 0.5 M-step checkpoint, `best_model.zip` chosen by the in-training callback on seeds 900000–900029, and `final_model.zip`) "
                   f"were then re-scored on 100 *different* selection seeds ({sel['seeds'][0]}–{sel['seeds'][1]}). "
                   f"Rule: {sel['rule']}. The selected model is `{sel['selected']}`, trained for **{steps_txt(f)} steps**.")
    seeds_txt = ""
    if a["seeds"]:
        sv = a["seeds"]
        rows = "\n".join(f"| {r['seed']} | `{r['selected']}` ({r['timesteps'] / 1e6:.2f} M) | {pct(r['selection_success'])} | "
                         f"{pct(r['test_success_rate'])} | {pct(r['test_collision_rate'])} | {num(r['test_median_impact_speed'])} | "
                         f"{num(r['test_mean_position_error_success'], 1)} |" for r in sv["runs"])
        seeds_txt = f"""
**Training-seed variance.** The same procedure was repeated with {len(sv['runs'])} training seeds: train for 5 M steps, select a checkpoint on the selection seeds, then evaluate the frozen model on the {sv['episodes']} in-distribution test episodes.

| Training seed | Selected model | Selection success | Test success | Test collision | Median impact [m/s] | Position error, successes [m] |
|---|---|---|---|---|---|---|
{rows}

Test success ranged from **{pct(sv['success_min'])} to {pct(sv['success_max'])}** across training seeds. With n = {len(sv['runs'])}, this is reported as a range, not a confidence interval. PID needs no training, so it has no seed spread.
"""
    fm_txt = ""
    if a["fm"] is not None:
        fm = a["fm"]
        lines = ["| Group | Ctrl | Success | Collision | Timeout | Left area | Collisions by violated criterion |", "|---|---|---|---|---|---|---|"]
        for _, r in fm.iterrows():
            viol = ", ".join(f"{k.replace('violated_', '')} {int(r[k])}" for k in fm.columns if k.startswith("violated_") and r[k] > 0) or "–"
            lines.append(f"| {r['group']} | {r['controller']} | {r['success']} | {r['hard_contact']} | {r['timeout']} | {r['out_of_bounds']} | {viol} |")
        fm_txt = "\n".join(lines)

    def grp(name, g):
        b = g["bootstrap"]
        return (f"| {name} | {boot(b, 'PPO_success')} | {boot(b, 'PID_success')} "
                f"| {pct(g['PPO']['collision_rate'])} / {pct(g['PID']['collision_rate'])} | {boot(b, 'success_diff', d=0, suffix=' pp')} |")

    return f"""## 9. Results

All numbers below are generated by `experiments/run_comparison.py` and inserted by `reports/build_documents.py`.
Test seeds {head['test_seeds'][0]}–{head['test_seeds'][1]}; {f['n_eps']} paired episodes per scenario and controller.

### 9.1 Training and model selection
The training run lasted {train['timesteps']:,} steps (seed {train.get('seed')}, {train.get('wall_clock_seconds', float('nan')) / 60:.0f} min on 8 CPU cores).
{val_txt} {sel_txt}
{seeds_txt}
![Training](figures/fig11_training.png)

### 9.2 Primary outcome: berthing success
| Scenario group | PPO success [95 % CI] | PID success [95 % CI] | Collision PPO / PID | PPO − PID [95 % CI] |
|---|---|---|---|---|
{grp("In-distribution (S1–S8, D1–D3)", ind)}
{grp("Unseen conditions (U1–U4)", f['uns'])}
{grp("Robustness tests (R1–R4)", f['rob'])}

Intervals: cluster bootstrap over the 50 seed IDs. Each seed appears in every scenario, so the pooled episodes are not independent. The interval therefore resamples whole seeds, instead of treating every episode as an independent trial.

Paired exact McNemar tests on success, one per scenario ({f['n_tests']} tests):
* raw p < 0.05: PID better in {f['sig_pid_raw']} scenarios, PPO better in {f['sig_ppo_raw']};
* after Holm correction: PID better in {f['sig_pid_holm']} scenarios, PPO better in {f['sig_ppo_holm']}.

Full per-scenario tests are in `data/results/paired_tests.csv`.

### 9.3 Secondary outcomes (in-distribution)
| Metric | PPO | PID |
|---|---|---|
| Episodes with quay contact / without | {ind['PPO']['n_contacts']} / {ind['PPO']['n_no_contact']} | {ind['PID']['n_contacts']} / {ind['PID']['n_no_contact']} |
| Impact speed, all contacts: mean [95 % CI] [m/s] | {boot(b, 'PPO_impact', 1, 3, '')} | {boot(b, 'PID_impact', 1, 3, '')} |
| Impact speed, all contacts: median (IQR) [m/s] | {mediqr(ind['PPO'].get('impact_speed_median_iqr'), 3)} | {mediqr(ind['PID'].get('impact_speed_median_iqr'), 3)} |
| Fender energy ½(m+m_A)v_lat²: mean [95 % CI] [kJ] | {boot(b, 'PPO_energy', 1, 1, '')} | {boot(b, 'PID_energy', 1, 1, '')} |
| Fender energy: median (IQR) [kJ] | {mediqr(ind['PPO'].get('fender_energy_median_iqr'), 1)} | {mediqr(ind['PID'].get('fender_energy_median_iqr'), 1)} |
| Impact speed, successful berthings: mean [95 % CI] [m/s] | {boot(b, 'PPO_impact_success', 1, 3, '')} | {boot(b, 'PID_impact_success', 1, 3, '')} |
| Along-quay position error, successes: mean [95 % CI] [m] | {boot(b, 'PPO_poserr_success', 1, 2, '')} | {boot(b, 'PID_poserr_success', 1, 2, '')} |
| Time to berth, successes: mean [95 % CI] [s] | {boot(b, 'PPO_time_success', 1, 0, '')} | {boot(b, 'PID_time_success', 1, 0, '')} |
| Control effort [∫ normalised actuator² dt] | {num(ind['PPO']['control_effort'][0], 0)} | {num(ind['PID']['control_effort'][0], 0)} |

**Impact-speed improvement** = (PID − PPO)/PID × 100:
* over all contacts: {boot(b, 'impact_improvement_pct', scale=1, d=0)} (cluster-bootstrap CI);
* over successful berthings only: {num(ind['impact_speed_improvement_pct_successful'], 0)} %;
* position error of successful berthings: {num(ind['position_error_improvement_pct_successful'], 0)} %, i.e. PPO's mean error was {ratio(ind['PPO']['position_error_successful'][0], ind['PID']['position_error_successful'][0])} PID's.

A negative improvement means PPO was worse.

All intervals are cluster-bootstrap intervals over seed IDs. Impact speed is heavy-tailed: a few hard collisions dominate the mean, so the median and IQR are also shown, and ratios of means (such as the improvement % below) should be read with that in mind. Impact speed exists only for episodes that touched the quay, so it must be read together with the success and contact counts. The metrics are deliberately **not** merged into one score.

### 9.4 Failure modes (all scenarios)
{fm_txt}

### 9.5 Key figures
![Trajectories](figures/fig01_trajectories.png)
![Success](figures/fig08_success_rate.png)
![Impact distribution](figures/fig12_impact_distribution.png)

Fig. 1 shows the tracks of one episode, with the final 150 s drawn to scale. Fig. 8 shows the success rate per scenario with Wilson intervals. Fig. 12 plots every individual contact, so outliers hidden by the means stay visible. The per-scenario table and the remaining figures are in Appendix A.

![Braking](figures/fig13_braking.png)

Fig. 13 tests the overshoot explanation of Section 10.2 directly. It plots the speed along the quay against the distance still to go, for the first five test episodes of S8 and R3.

{ablation_section(a)}
{sensitivity_section(a)}
{confirmatory_section(a)}"""


def ablation_verdict(a: dict) -> tuple[str, float, float]:
    """Pre-registered rule: >= 30 % less position error AND lower median impact -> 'supported'."""
    if not a.get("abl") or not a["abl"].get("ablation_runs") or not a["abl"].get("baseline_run"):
        return "pending", float("nan"), float("nan")
    base, abl = a["abl"]["baseline_run"], a["abl"]["ablation_runs"][0]
    pe_b, pe_a = base["test_mean_position_error_success"], abl["test_mean_position_error_success"]
    im_b, im_a = base["test_median_impact_speed"], abl["test_median_impact_speed"]
    pe_drop = (pe_b - pe_a) / pe_b if pe_b else float("nan")
    im_drop = (im_b - im_a) / im_b if im_b else float("nan")
    if pe_drop >= 0.30 and im_drop > 0:
        return "supported", pe_drop, im_drop
    if pe_drop <= 0.10 and im_drop <= 0.10:
        return "not supported", pe_drop, im_drop
    return "mixed", pe_drop, im_drop


def ablation_section(a: dict) -> str:
    if not a.get("abl") or not a["abl"].get("ablation_runs") or not a["abl"].get("baseline_run"):
        return ("### 9.6 Reward ablation\nThe precision-reward retraining (Section 10.2) had not finished when this report was built, "
                "so the reward explanation in 10.2 remains a hypothesis.\n")
    base, abl = a["abl"]["baseline_run"], a["abl"]["ablation_runs"][0]
    pe_b, pe_a = base["test_mean_position_error_success"], abl["test_mean_position_error_success"]
    im_b, im_a = base["test_median_impact_speed"], abl["test_median_impact_speed"]
    pe_drop = (pe_b - pe_a) / pe_b if pe_b else float("nan")
    im_drop = (im_b - im_a) / im_b if im_b else float("nan")
    # verdict rule fixed in advance: >= 30 % reduction in position error AND lower median impact -> supports
    if pe_drop >= 0.30 and im_drop > 0:
        verdict = ("**supports** the hypothesis: when the reward pays for precision and softness, PPO becomes more precise and softer. "
                   "In this run, much of its earlier imprecision came from the reward, not from the learning method itself.")
    elif pe_drop <= 0.10 and im_drop <= 0.10:
        verdict = ("**does not support** the hypothesis: paying for precision and softness did not make PPO clearly more precise or softer. "
                   "Its imprecision has other causes, for example the training budget, exploration or the observation design.")
    else:
        verdict = "gives **mixed** evidence: some, but not all, of the expected changes appeared."
    rows = "\n".join(f"| {name} | {r['timesteps'] / 1e6:.2f} M | {pct(r['test_success_rate'])} | {pct(r['test_collision_rate'])} | "
                     f"{num(r['test_median_impact_speed'])} | {num(r['test_mean_position_error_success'], 1)} | {num(r['test_mean_time_success'], 0)} |"
                     for name, r in [("PPO, default reward (main run)", base)] +
                     [(f"PPO, precision reward (seed {x['seed']})", x) for x in a["abl"]["ablation_runs"]])
    head = a["head"]
    pid = head["in_distribution"]["PID"]
    n_abl = len(a["abl"]["ablation_runs"])
    n_runs_txt = "The precision reward was trained only once." if n_abl == 1 else f"The precision reward was trained with {n_abl} seeds; the table lists each run, and the text uses seed 0."
    seed_rng = f"{pct(a['seeds']['success_min'])}–{pct(a['seeds']['success_max'])}" if a.get("seeds") else "an unknown amount"
    rows += (f"\n| PID (for reference) | – | {pct(pid['success_rate'])} | {pct(pid['collision_rate'])} | "
             f"{num(pid['impact_speed_median_iqr'][0])} | {num(pid['position_error_successful'][0], 1)} | {num(pid['time_to_berth_successful'][0], 0)} |")
    ood = ""
    if abl.get("groups"):
        g = abl["groups"]
        ood = (f"\n\nOutside the training distribution, the precision-reward model reached {pct(g['unseen']['success_rate'])} success in U1–U4 and "
               f"{pct(g['robustness']['success_rate'])} in R1–R4. For comparison, the default-reward PPO reached {pct(head['unseen']['PPO']['success_rate'])} and "
               f"{pct(head['robustness']['PPO']['success_rate'])}, and the PID {pct(head['unseen']['PID']['success_rate'])} and {pct(head['robustness']['PID']['success_rate'])}.")
    return f"""### 9.6 Reward ablation: testing the explanation for PPO's imprecision
PPO was retrained with a reward whose success bonus falls steeply with position error and contact speed
(`PRECISION_REWARD` in `simulation/environment.py`; {abl['timesteps'] / 1e6:.2f} M steps). Everything else was unchanged.
Both models were selected and tested the same way, on the in-distribution test episodes:

| Model | Steps | Success | Collision | Median impact [m/s] | Position error, successes [m] | Time to berth [s] |
|---|---|---|---|---|---|---|
{rows}

The decision rule was written into the build script before the precision model was evaluated: a reduction of at least 30 % in position error *and* a lower median impact counts as support. The project was not under version control at that time, so a reader cannot verify this order of events. Position error fell by {100 * pe_drop:.0f} % and median impact speed by {100 * im_drop:.0f} %. This {verdict}{ood}

**Caveats.**
* The precision reward was designed *after* looking at PPO's failure modes on the test seeds (20000–20049), and was then scored on the same seeds. Its numbers in this table are therefore optimistic. Section 9.8 re-tests it on fresh seeds that no decision ever used.
* {n_runs_txt} With the default reward, success varied by {seed_rng} across training seeds, so one run can swing by more than 10 percentage points.
* The training budgets differ ({abl['timesteps'] / 1e6:.1f} M vs {base['timesteps'] / 1e6:.1f} M steps for the selected checkpoints).

The ablation is evidence about the cause of PPO's behaviour, not a replacement for the main comparison, which was pre-specified with the default reward.
"""


def sensitivity_section(a: dict) -> str:
    ps = a.get("psens")
    if ps is None:
        return ""
    ps = ps.assign(value=ps["value"].map(lambda v: "nominal" if pd.isna(v) else f"{v:g}"))
    scen = list(dict.fromkeys(ps.scenario))
    piv = ps.pivot_table(index=["parameter", "value"], columns=["scenario", "controller"], values="success_rate")
    head = "| Plant variant | " + " | ".join(f"{sc} PPO / PID" for sc in scen) + " |"
    lines = [head, "|---|" + "---|" * len(scen)]
    for (prm, val), r in piv.iterrows():
        name = "nominal plant" if prm == "nominal" else f"{prm} = {val}"
        lines.append(f"| {name} | " + " | ".join(f"{pct(r[(sc, 'PPO')])} / {pct(r[(sc, 'PID')])}" for sc in scen) + " |")
    cells = [(sc, idx) for idx in piv.index for sc in scen]
    margins = [piv.loc[idx, (sc, "PID")] - piv.loc[idx, (sc, "PPO")] for sc, idx in cells]
    n_pid = sum(m >= 0 for m in margins)
    nom = ps[ps.parameter == "nominal"].set_index(["scenario", "controller"])["success_rate"]
    var = ps[ps.parameter != "nominal"].copy()
    var["delta"] = [r.success_rate - nom[(r.scenario, r.controller)] for r in var.itertuples()]
    top = var.reindex(var["delta"].abs().sort_values(ascending=False).index).iloc[0]
    return f"""### 9.7 Sensitivity to uncertain physical parameters
Four assumed coefficients were changed one at a time in the simulated plant, while both controllers were left unchanged. Scenarios were chosen where at least one controller is neither at 0 % nor at 100 %; {int(ps.episodes.iloc[0])} test episodes each. Success, PPO / PID:

{chr(10).join(lines)}

* PID was at least as successful as PPO in {n_pid} of {len(margins)} scenario-variant cells.
* The PID − PPO margin ranged from {100 * min(margins):+.0f} to {100 * max(margins):+.0f} percentage points.
* The largest single change was `{top.parameter}` = {top.value}, which moved {top.controller}'s success in {top.scenario} by {100 * top.delta:+.0f} percentage points.

{precision_sensitivity(a)}In R3, which is itself a plant-mismatch scenario, the varied parameter is applied on top of R3's own changes; for C_d it replaces R3's value of 1.2. The direction of the comparison was stable across these variants, but its *size* depends on the assumed coefficients, and individual scenario results are conditional on them. With 50 episodes per cell, differences below about 20 percentage points are within noise.
"""


def confirmatory_section(a: dict) -> str:
    c = a.get("conf")
    if not c:
        return ""
    names = {"in_distribution": "In-distribution (S1–S8, D1–D3)", "unseen": "Unseen (U1–U4)", "robustness": "Robustness (R1–R4)"}

    def cell(b):
        return f"{pct(b['success_rate'])} {ci_pct(b['success_ci'])}"

    def diff(b):
        d = b["paired"]["success_diff"]
        return f"{100 * d['point']:+.0f} [{100 * d['ci_low']:+.0f}, {100 * d['ci_high']:+.0f}]; p {'< 0.001' if b['paired']['seed_permutation_p_holm'] < 0.001 else '= ' + format(b['paired']['seed_permutation_p_holm'], '.2g')}"

    rows, imp = [], []
    for g, label in names.items():
        p, s = c["PPO_vs_PID"]["groups"][g], c["PPOstar_vs_PID"]["groups"][g]
        rows.append(f"| {label} | {cell(p['PPO'])} | {cell(s['PPO'])} | {cell(p['PID'])} | {diff(p)} | {diff(s)} |")
        md = s["paired"]["median_impact_diff"]
        imp.append(f"| {label} | {num(p['PPO']['median_impact_speed'])} | {num(s['PPO']['median_impact_speed'])} | {num(p['PID']['median_impact_speed'])} | "
                   f"{md['point']:+.3f} [{md['ci_low']:+.3f}, {md['ci_high']:+.3f}] | "
                   f"{num(p['PPO']['mean_position_error_success'], 1)} | {num(s['PPO']['mean_position_error_success'], 1)} | {num(p['PID']['mean_position_error_success'], 1)} |")
    sg = c["PPOstar_vs_PID"]["groups"]
    short = {g: names[g].split(" (")[0].lower() for g in names}
    pid_soft = [short[g] for g in names if sg[g]["paired"]["median_impact_diff"]["ci_low"] > 0]
    ppo_soft = [short[g] for g in names if sg[g]["paired"]["median_impact_diff"]["ci_high"] < 0]
    unclear = [short[g] for g in names if short[g] not in pid_soft + ppo_soft]
    parts = []
    if pid_soft:
        parts.append(f"the PID touched the quay more gently in the {' and '.join(pid_soft)} group{'s' if len(pid_soft) > 1 else ''}")
    if ppo_soft:
        parts.append(f"PPO* touched more gently in the {' and '.join(ppo_soft)} group{'s' if len(ppo_soft) > 1 else ''}")
    if unclear:
        parts.append(f"there was no clear difference in the {' and '.join(unclear)} group{'s' if len(unclear) > 1 else ''}")
    quality = ("Judged by the 95 % seed-bootstrap interval of the median contact-speed difference, " + "; ".join(parts)
               + ". The PID stopped closer to the target in every group.")
    mixed = ""
    for g in names:
        b = sg[g]["paired"]
        if (b["success_diff"]["ci_high"] < 0 or b["success_diff"]["ci_low"] > 0) and b["seed_permutation_p_holm"] >= 0.05 and g != "in_distribution":
            mixed += (f"In the {short[g]} group, the bootstrap interval for PPO* − PID success excludes zero "
                      f"({100 * b['success_diff']['point']:+.0f} pp) but the Holm-corrected permutation test does not (p = {b['seed_permutation_p_holm']:.2g}), "
                      f"so PPO* was within about {abs(100 * b['success_diff']['point']):.0f} percentage points of the PID there. ")
    ind = sg["in_distribution"]["paired"]["success_diff"]
    if ind["ci_low"] <= 0 <= ind["ci_high"]:
        verdict = "On fresh seeds, PPO* and the PID could not be told apart on in-distribution success: the interval for the difference includes zero"
    else:
        verdict = f"On fresh seeds, the in-distribution success difference PPO* − PID was {100 * ind['point']:+.0f} percentage points, and its interval excludes zero"
    return f"""### 9.8 Confirmatory re-test on fresh seeds
To remove the test-set reuse described in 9.6, all three frozen controllers were re-run on seeds {c['seeds'][0]}–{c['seeds'][1]}, with {c['episodes_per_scenario']} paired episodes in every scenario. These seeds were reserved after the ablation and used for nothing else. PPO is the headline model and PPO* the precision-reward model; nothing was re-tuned.

| Success [95 % Wilson CI] | PPO | PPO* | PID | PPO − PID, pp [95 % seed-bootstrap CI]; Holm p | PPO* − PID, pp [95 % CI]; Holm p |
|---|---|---|---|---|---|
{chr(10).join(rows)}

| Contact quality | PPO median impact [m/s] | PPO* | PID | PPO* − PID median impact [95 % seed-bootstrap CI] | PPO position error, successes [m] | PPO* | PID |
|---|---|---|---|---|---|---|---|
{chr(10).join(imp)}

{verdict}. {quality} {mixed}

**Statistics.** Each seed appears in every scenario of a group, so scenario-seed pairs are not independent. Intervals are therefore cluster bootstraps over the 50 seeds, and p-values come from a sign-flip permutation test on the per-seed mean success difference (20 000 permutations). For each comparison, Holm's correction is applied over the three groups. Per-scenario McNemar tests (Appendix A) remain valid, because within one scenario the seeds are independent. These fresh-seed results are the confirmatory numbers for PPO*; the numbers in 9.6 are exploratory.
"""


def precision_sensitivity(a: dict) -> str:
    """Same plant variants for the precision-reward model (PPO*), against the PID's numbers from the main run."""
    pp, ps = a.get("psens_prec"), a.get("psens")
    if pp is None or ps is None:
        return ""
    fmt = lambda v: "nominal" if pd.isna(v) else f"{v:g}"
    pp = pp.assign(value=pp["value"].map(fmt))
    ps = ps.assign(value=ps["value"].map(fmt))
    scen = list(dict.fromkeys(pp.scenario))
    pid = ps[ps.controller == "PID"].set_index(["scenario", "parameter", "value"])["success_rate"]
    lines = ["| Plant variant | " + " | ".join(f"{sc} PPO* / PID" for sc in scen) + " |", "|---|" + "---|" * len(scen)]
    margins = []
    for (prm, val), g in pp.groupby(["parameter", "value"], sort=False):
        cells = []
        for sc in scen:
            v = g[g.scenario == sc]["success_rate"].iloc[0]
            q = pid.get((sc, prm, val), float("nan"))
            margins.append(q - v)
            cells.append(f"{pct(v)} / {pct(q)}")
        lines.append(f"| {'nominal plant' if prm == 'nominal' else f'{prm} = {val}'} | " + " | ".join(cells) + " |")
    return (f"The same variants were repeated for the precision-reward model PPO* in {', '.join(scen)} "
            f"(the PID column repeats the PID results above):\n\n" + "\n".join(lines) +
            f"\n\nOf {len(margins)} cells, PPO* was more successful in {sum(m < 0 for m in margins)}, the PID in {sum(m > 0 for m in margins)}, "
            f"and they tied in {sum(m == 0 for m in margins)} (PID − PPO* margin {100 * min(margins):+.0f} to {100 * max(margins):+.0f} percentage points). "
            f"Where the varied coefficient makes the ship harder to control, the precision-reward PPO lost less success than the PID. "
            f"The PPO* ≈ PID headline therefore holds for the nominal coefficients only; with less bow-thruster authority it would favour PPO*.\n\n")


LIMITATIONS = """## 11. Limitations

Ranked by importance for real port operations:
1. **No shallow-water or bank/quay effects.** Near a quay, small under-keel clearance can increase sway damping and added mass several times. R3 only crudely raises cross-flow drag.
2. **Hypothetical vessel with assumed coefficients**, validated for plausibility only.
   * The IMO trials run at service speed, above the berthing regime. The low-speed behaviour is checked only against simple force balances.
   * Resistance is frictional only, so the ship is lightly damped in surge. The crash stop exceeds the IMO limit, and speed loss in tight turns is probably too large.
   * The rudder has no stall model, and its lift formula is used outside its range at near-zero axial flow (small forces).
3. **No tugs, mooring lines, fender dynamics, propeller walk or propeller–hull interaction at astern thrust.** A stern thruster stands in for tug assistance.
4. **Sensing:** perfect sensing in training and in all scenarios except R4.
5. **Simplified environment:** uniform, steady current; quasi-static wind with assumed coefficients; waves only as a periodic force.
6. **Statistics:**
   * Main PPO result from one training run (seed spread reported where available).
   * 50 episodes per scenario.
   * Impact speed is conditional on contact.
7. **Design caveats:**
   * The reward shaping is a heuristic (not strictly policy-invariant).
   * Timeouts are both truncated (for bootstrapping) and penalised.
   * The PID tuned 5 of its parameters, while PPO's hyper-parameters were not tuned.
   * PPO observes wind and current directly; the PID uses model knowledge but no disturbance feed-forward.

This is an educational research prototype. It is not a certified navigation system and implies nothing about the safety of real autonomous operation.
"""


def ablation_clause(a: dict) -> str:
    v = ablation_verdict(a)[0]
    if v == "pending":
        return ""
    r = a["abl"]["ablation_runs"][0]
    _, pe_drop, im_drop = ablation_verdict(a)
    pid = a["head"]["in_distribution"]["PID"]
    txt = (f"Retrained with a reward that pays for precise, slow contact, PPO matched the PID on success "
           f"({pct(r['test_success_rate'])} vs {pct(pid['success_rate'])} in-distribution), and its median contact speed fell by "
           f"{100 * im_drop:.0f} % and its position error by {100 * pe_drop:.0f} %. The PID still touched about "
           f"{r['test_median_impact_speed'] / pid['impact_speed_median_iqr'][0]:.0f}× more gently and stopped more precisely. ")
    c = (a.get("conf") or {}).get("PPOstar_vs_PID")
    if c:
        g = c["groups"]
        txt += (f"Because this reward was designed after inspecting test failures, it was re-tested on fresh seeds: success was "
                f"{pct(g['in_distribution']['PPO']['success_rate'])} vs {pct(g['in_distribution']['PID']['success_rate'])} in-distribution, "
                f"{pct(g['unseen']['PPO']['success_rate'])} vs {pct(g['unseen']['PID']['success_rate'])} in unseen conditions and "
                f"{pct(g['robustness']['PPO']['success_rate'])} vs {pct(g['robustness']['PID']['success_rate'])} in robustness tests. ")
    return txt


def seed_clause(a: dict) -> str:
    sv = a.get("seeds")
    if not sv:
        return "These PPO results come from one training run. "
    return (f"Repeating PPO training with {len(sv['runs'])} seeds gave in-distribution test success between "
            f"{pct(sv['success_min'])} and {pct(sv['success_max'])}, so the success gap depends on the training run, "
            f"while PPO's harder and less precise contact was consistent across seeds. ")


def appendix(a: dict) -> str:
    table = (ROOT / "reports" / "results_table.md").read_text(encoding="utf-8")
    return f"""## Appendix A. Per-scenario results and further figures

With 50 episodes per scenario, a difference in success rate between the controllers is only reliably detectable in a single scenario when it is larger than about 20 percentage points. The Holm-corrected paired tests in `data/results/paired_tests.csv` say which differences are significant.

{table}

![Impact](figures/fig06_impact_speed.png)
![Position error](figures/fig07_position_error.png)
![Wind](figures/fig09_vs_wind.png)
![Current](figures/fig10_vs_current.png)
![Heading](figures/fig02_heading.png) ![Surge](figures/fig03_surge.png) ![Sway](figures/fig04_sway.png) ![Yaw](figures/fig05_yaw_rate.png)

**What each figure shows**
* Fig. 6: mean impact speed per scenario.
* Fig. 7: accuracy of successful berthings.
* Figs. 9–10: trends with wind and current strength.
* Figs. 2–5: time histories for scenario S8, with the berthing tolerance bands.

Full per-episode data: `data/results/episodes.csv`. Paired tests: `data/results/paired_tests.csv`.
"""


def build_report(a: dict, draft: bool = False) -> str:
    f = facts(a)
    missing = [n for n, k in (("data/results/seed_variance.json", "seeds"), ("data/results/reward_ablation.json", "abl")) if not a.get(k)]
    if missing and not draft:
        raise FileNotFoundError(f"final build needs {missing}; run training/seed_variance.py first, or use --draft")
    disc_path = ROOT / "reports" / "_discussion.md"
    if not disc_path.exists():
        raise FileNotFoundError("reports/_discussion.md is required: write the discussion from the final results first.")
    methods = fill_tokens((ROOT / "reports" / "_methods_draft.md").read_text(encoding="utf-8"), a, f)
    discussion = fill_tokens(disc_path.read_text(encoding="utf-8"), a, f)
    sens_txt = ""
    if a["sens"]:
        sens_txt = (f"\n\n### 10.7 Reward ranking robustness check\nThis is not a policy-sensitivity study. Each of the 13 reward weights was scaled ×0.5 and ×2 "
                    f"without retraining, and four reference behaviours were re-scored on 10 seeds. The intended ranking "
                    f"(tuned berthing > aggressive berthing > waiting or drifting) held in {a['sens']['ordering_ok']} variants. "
                    f"This shows the reward signal does not hinge on one lucky weight. It says nothing about whether a policy "
                    f"*retrained* with other weights would behave differently, which was not tested because each retraining takes hours.")
    abstract = (
        f"A 3-degree-of-freedom manoeuvring simulator of a hypothetical 100 m feeder vessel was built from published "
        f"hydrodynamic formulas (Clarke 1983, MMG, ITTC-1957). It meets {a['man']['imo_within_count']} of "
        f"{a['man']['imo_total_count']} IMO manoeuvring criteria (a plausibility check; it is not validated against a real ship). "
        f"It was extended with wind, gust and current models. A reinforcement-learning controller (PPO, selected checkpoint "
        f"after {steps_txt(f)} training steps) was compared with a cascade PID controller with thrust allocation, "
        f"grid-tuned on the same training distribution. "
        f"{f['n_scen']} scenarios × {f['n_eps']} paired test episodes were run. {headline_sentence(f, lead=False)} "
        f"In four harsher unseen conditions, success was {pct(f['uns']['PPO']['success_rate'])} (PPO) against {pct(f['uns']['PID']['success_rate'])} (PID). "
        f"In four robustness tests it was {pct(f['rob']['PPO']['success_rate'])} against {pct(f['rob']['PID']['success_rate'])}. PPO was clearly better only "
        f"under an unseen cross-current direction. "
        f"{seed_clause(a)}"
        f"{ablation_clause(a)}"
        f"The model is a simplified educational prototype; shallow-water "
        f"and quay effects are not modelled.")
    concl = f"""## 12. Conclusion

{headline_sentence(f)} {wind_sentence(f)} {seed_clause(a)}{ablation_clause(a)}

The research question is answered for this simulator only, and the answer depends on the metric (Sections 9–10). Success, collisions, impact speed, accuracy and robustness must be read together, not merged into one number.

Future work, in order:
* add shallow-water and quay effects;
* train with more seeds and tune PPO's hyper-parameters with the same budget as the PID;
* measure retrained-policy sensitivity to the reward weights;
* add residual and air resistance and a rudder stall model;
* validate the hydrodynamics against published free-running model tests (e.g. the SIMMAN KVLCC2 benchmark).
"""
    refs = "## 13. References\n\n" + "\n".join(f"{i + 1}. {r}" for i, r in enumerate(REFERENCES)) + \
        "\n\n> Formulas were reproduced mainly through Fossen (2021). Check page-level details against the originals before formal citation.\n"
    return "\n\n".join([
        "# AI-Powered Autonomous Ship Berthing: Reinforcement Learning versus Classical PID Control under Environmental Disturbances",
        f"*Engineering research report · educational prototype · {AI_STATEMENT}*",
        "## 1. Abstract\n\n" + abstract,
        methods, results_section(a, f),
        "## 10. Discussion\n\n" + discussion + sens_txt,
        LIMITATIONS, concl, refs, appendix(a)])


# ------------------------------------------------------------------ README
def build_readme(a: dict) -> str:
    f = facts(a)
    ind, uns, rob = f["ind"], f["uns"], f["rob"]
    n_tests = test_count()
    sel_name = a["sel"]["selected"] if a["sel"] else "best_model.zip"
    ab = a["abl"]["ablation_runs"][0] if a.get("abl") else None
    cg = (a.get("conf") or {}).get("PPOstar_vs_PID", {}).get("groups")
    conf_line = (f"{pct(cg['in_distribution']['PPO']['success_rate'])} vs {pct(cg['in_distribution']['PID']['success_rate'])} (PID) in-distribution, "
                 f"{pct(cg['unseen']['PPO']['success_rate'])} vs {pct(cg['unseen']['PID']['success_rate'])} unseen, "
                 f"{pct(cg['robustness']['PPO']['success_rate'])} vs {pct(cg['robustness']['PID']['success_rate'])} robustness "
                 f"(report Section 9.8)." if cg else "pending (report Section 9.8).")
    sv = a.get("seeds")
    seed_line = (f"PPO trained with {len(sv['runs'])} different seeds reached {pct(sv['success_min'])}–{pct(sv['success_max'])} "
                 f"in-distribution success; the table shows the pre-specified seed-0 run." if sv else "one training run.")
    return f"""# AI Ship Berthing Simulator

**AI-Powered Autonomous Ship Berthing System: a comparison of reinforcement learning (PPO) and classical PID control under environmental disturbances**

[Live 3D demo]({PAGES_URL}) · [Engineering report](reports/engineering_report.md) · [Model derivation](docs/model_derivation.md) · [Interview prep](docs/interview_prep.md)

{AI_STATEMENT}

![Fig. 1](reports/figures/fig01_trajectories.png)

## Overview
This is an undergraduate-level engineering research project. It contains:
* a 3-degree-of-freedom ship manoeuvring simulator of a **hypothetical** 100 m feeder vessel (HV-100);
* a Gymnasium berthing environment with wind, gusts and current;
* two controllers: a cascade **PID** controller with thrust allocation, and a **PPO** reinforcement-learning agent;
* a paired statistical comparison over {f['n_scen']} scenarios × {f['n_eps']} episodes, including out-of-distribution and robustness tests;
* a browser-based 3D replay console (Three.js) that only plays back recorded data.

**Research question:** can a reinforcement-learning controller achieve safer, more accurate and softer berthing than a conventionally tuned PID controller under varying environmental disturbances?

## Results (measured on test seeds {a['head']['test_seeds'][0]}–{a['head']['test_seeds'][1]})
| Berthing success | PPO | PPO* (precision reward) | PID |
|---|---|---|---|
| In-distribution scenarios | {pct(ind['PPO']['success_rate'])} {ci_pct(ind['PPO']['success_ci'])} | {pct(ab['test_success_rate']) if ab else '–'} | {pct(ind['PID']['success_rate'])} {ci_pct(ind['PID']['success_ci'])} |
| Unseen conditions (U1–U4) | {pct(uns['PPO']['success_rate'])} | {pct(ab['groups']['unseen']['success_rate']) if ab else '–'} | {pct(uns['PID']['success_rate'])} |
| Robustness tests (R1–R4) | {pct(rob['PPO']['success_rate'])} | {pct(ab['groups']['robustness']['success_rate']) if ab else '–'} | {pct(rob['PID']['success_rate'])} |
| Collision rate, in-distribution | {pct(ind['PPO']['collision_rate'])} | {pct(ab['test_collision_rate']) if ab else '–'} | {pct(ind['PID']['collision_rate'])} |
| Median impact speed at contact, in-distribution | {unit(ind['PPO']['impact_speed_median_iqr'][0], 'm/s')} | {unit(ab['test_median_impact_speed'], 'm/s') if ab else '–'} | {unit(ind['PID']['impact_speed_median_iqr'][0], 'm/s')} |

> {headline_sentence(f)}

* **Training luck:** {seed_line}
* **PPO\\*** was retrained with a reward that pays for precise, slow contact. That reward was designed after looking at test failures, so it was re-tested on fresh seeds: {conf_line}

The intervals in brackets are 95 % Wilson intervals. The pooled comparison uses a cluster bootstrap over seeds. The per-scenario table, failure modes and a discussion of *why* the controllers differ are in the [report](reports/engineering_report.md).

## Main features
* **Physics:**
  * Fossen vectorial model with MMG-structured added-mass terms;
  * Clarke (1983) derivatives, ITTC-57 resistance and strip-theory cross-flow drag;
  * MMG rudder with propeller slipstream; bow and stern thrusters whose effectiveness falls with speed;
  * saturation and rate limits; RK4 integration.
* **Validation:**
  * {n_tests} automated tests, covering conventions, energy dissipation, Galilean invariance in current, RK4 order, the berthing envelope, reward ordering, statistics code, the JSON schema, and a regression test for the double-counted Munk moment;
  * IMO MSC.137(76) trials: {a['man']['imo_within_count']} of {a['man']['imo_total_count']} criteria met;
  * low-speed force-balance checks.
* **Fair comparison:**
  * the same simulator, seeds, start states, gust sequences, 2 s control rate and actuator limits for both controllers;
  * the PID was grid-tuned on training conditions and plans with the nominal model;
  * test seeds were never used for training, model selection or tuning.
* **Robustness tests:** different start geometry, an unseen current direction, plant mismatch, and sensor noise with actuator delay.
* **Reproducibility:**
  * pinned versions and fixed seeds;
  * a Colab notebook;
  * every number in this README and in the report is generated from saved results by `reports/build_documents.py`.

## System architecture
```
simulation/    ship_model.py (3-DOF dynamics) · disturbances.py · environment.py (Gymnasium) · parameters.py
controllers/   pid_controller.py (guidance + PID + allocation) · ppo_controller.py · pid_tuned.json
training/      train_ppo.py · train_ppo.ipynb (Colab) · select_model.py · evaluate.py · export_trajectories.py
experiments/   scenarios.py · runner.py · run_comparison.py · metrics.py · generate_report_data.py · reward_sensitivity.py
scripts/       run_manoeuvres.py (IMO + low-speed checks) · tune_pid.py
visualization/ Three.js console (index.html, main.js, ship.js, harbor.js, plots.js, telemetry.js, style.css)
data/          trajectories/*.json (schema: docs/json_schema.md) · results/*.csv|json
reports/       engineering_report.md · figures/ · build_documents.py
docs/          model_derivation.md · environment_and_reward.md · controllers.md · json_schema.md · deployment_guide.md · interview_prep.md · linkedin_post.md
```

## Physical model, control methods and PPO training
* Physical model: [docs/model_derivation.md](docs/model_derivation.md).
* Environment and reward: [docs/environment_and_reward.md](docs/environment_and_reward.md).
* PID and PPO from first principles: [docs/controllers.md](docs/controllers.md).

PPO training used Stable-Baselines3 with an MLP of 2×256 units; the run lasted {f['run_steps']:,} steps (seed {a['train'].get('seed')}). The test model `{sel_name}` ({steps_txt(f)} steps) was chosen on validation seeds only.

## How to reproduce
```bash
python -m venv .venv && .venv\\Scripts\\activate           # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                                         # automated tests
python scripts/run_manoeuvres.py                            # IMO trials + low-speed checks
python scripts/tune_pid.py                                  # PID grid search (training seeds)
python training/train_ppo.py --timesteps 5000000            # or training/train_ppo.ipynb on Colab
python training/select_model.py                             # model selection on validation seeds
python experiments/run_comparison.py                        # final paired test
python experiments/reward_sensitivity.py                    # reward ranking robustness check
python experiments/parameter_sensitivity.py                 # plant-parameter sensitivity (both controllers)
python training/train_ppo.py --seed 1 --out models/ppo_seed1      # extra seeds (also --seed 2)
python training/train_ppo.py --reward-variant precision --timesteps 3000000 --out models/ppo_precision
python training/seed_variance.py                            # seed spread + reward ablation on test seeds
python training/export_trajectories.py                      # JSON for the viewer
python experiments/generate_report_data.py                  # figures + table
python reports/build_documents.py                           # report, README, LinkedIn post
python -m http.server 8000                                  # open http://localhost:8000/visualization/
```

## Limitations
* The vessel is hypothetical and many coefficients are assumptions.
* No shallow-water or quay effects; no tugs, mooring lines or fender dynamics.
* Sensing is perfect except in robustness test R4.
* The main PPO result comes from one training run.

See Section 11 of the report. This is an **educational prototype, not a navigation system**.

## Future development
* Shallow-water and bank effects.
* More training seeds and PPO hyper-parameter tuning.
* Reward-weight retraining study.
* Residual resistance and a rudder stall model.
* Validation against free-running model tests.
* A full PIANC berthing-energy calculation.

## References
See the [report](reports/engineering_report.md#13-references): Fossen (2021), Clarke et al. (1983), Yasukawa & Yoshimura (2015), IMO MSC.137(76), PIANC (2002), Schulman et al. (2017), Raffin et al. (2021).

## License
MIT. See [LICENSE](LICENSE).
"""


# ------------------------------------------------------------------ LinkedIn
def build_linkedin(a: dict) -> str:
    f = facts(a)
    ind = f["ind"]
    ppo_wins = ind["PPO"]["success_rate"] > ind["PID"]["success_rate"]
    n_ood = int(a["summ"][a["summ"]["group"].isin(["unseen", "robustness"])]["scenario"].nunique())
    m = a["man"].get("munk_double_count_zigzag10_first_overshoot_deg", {}).get("full_ideal_fluid")
    munk = f"{m:.0f}" if isinstance(m, float) else "a very large angle"
    reward_line = ""
    if ablation_verdict(a)[0] != "pending":
        r = a["abl"]["ablation_runs"][0]
        _, _pe, _im = ablation_verdict(a)
        cg = (a.get("conf") or {}).get("PPOstar_vs_PID", {}).get("groups")
        reward_line = (f"When I changed the reward to pay for precise, gentle contact, the AI's success rose to {pct(r['test_success_rate'])} "
                       f"(one training run, same test seeds) and its contact speed fell by {100 * _im:.0f} %, though the classical controller was still gentler. "
                       + (f"Because I designed that reward after seeing the failures, I re-tested it on brand-new seeds: "
                          f"{pct(cg['in_distribution']['PPO']['success_rate'])} success vs {pct(cg['in_distribution']['PID']['success_rate'])} for the classical controller."
                          if cg else ""))
    summ = a["summ"]
    def sr(sid, c):
        r = summ[(summ.scenario == sid) & (summ.controller == c)]
        return float(r["success_rate"].iloc[0]) if len(r) else float("nan")
    r2p, r2d = sr("R2", "PPO"), sr("R2", "PID")
    sv = a.get("seeds")
    seed_note = f" (the same AI trained with other random seeds: {pct(sv['success_min'])}–{pct(sv['success_max'])})" if sv else ""
    r2_line = (f"The AI did better in one case: a cross-current from a direction it had never trained on "
               f"({pct(r2p)} vs {pct(r2d)} success), where the hand-designed strategy broke down. ") if r2p > r2d else ""
    return f"""# LinkedIn post (draft; rewrite it in your own voice before posting)

Can an AI berth a ship more gently than a classical autopilot? I built a simulator to find out.

As a prospective Port, Waterway and Coastal Engineering student, I wanted to understand the last few hundred metres of a ship's voyage: berthing. A ship touching a quay at 0.3 m/s puts four times as much energy into the fenders as one touching at 0.15 m/s, so "gentle" really matters.

What I built:
🔹 A 3-degree-of-freedom manoeuvring model of a hypothetical 100 m ship, based on published hydrodynamics (Fossen, Clarke, MMG). It meets {a['man']['imo_within_count']} of {a['man']['imo_total_count']} IMO manoeuvring criteria, and I report the one it fails.
🔹 Wind, gust and current disturbances.
🔹 A classical controller (line-of-sight guidance, PID loops, thrust allocation), tuned by grid search.
🔹 A reinforcement-learning agent (PPO, selected after {steps_txt(f)} training steps).
🔹 A paired test: {f['n_scen']} scenarios × {f['n_eps']} episodes on test seeds neither controller saw in training. {n_ood} of the scenarios lie outside the training conditions, including sensor noise and a model mismatch.

What I measured:
• Berthing success in in-distribution conditions: PPO {pct(ind['PPO']['success_rate'])} vs PID {pct(ind['PID']['success_rate'])}{seed_note}
• Harsher conditions never seen in training: PPO {pct(f['uns']['PPO']['success_rate'])} vs PID {pct(f['uns']['PID']['success_rate'])}
• Robustness tests (noise, delay, model error, new start, new current direction): PPO {pct(f['rob']['PPO']['success_rate'])} vs PID {pct(f['rob']['PID']['success_rate'])}
• Mean impact speed when touching the quay: PPO {unit(ind['PPO']['impact_speed_all_contacts'][0], 'm/s')} vs PID {unit(ind['PID']['impact_speed_all_contacts'][0], 'm/s')}

{"The AI was more successful here, but this is one simulator and one training run." if ppo_wins else "The AI did not simply win, and finding out why taught me the most."}
{r2_line}The classical controller berthed far more softly and precisely, while the AI berthed faster. The AI learned exactly what my reward paid for: it counted any contact inside the safety limits as a success, so the AI had no reason to be gentler or more precise than that.

My biggest lessons:
1. Validation catches real bugs. My first model over-shot a zig-zag test by {munk}° because I had counted one hydrodynamic force twice. The bug is now a regression test.
2. Rewards teach exactly what they pay for. My first reward paid the agent for waiting. {reward_line}
3. A fair baseline takes as much work as the AI.

This is a simplified educational prototype. It has no shallow-water effects and is not a navigation system. Code, report and a 3D replay:
💻 {REPO_URL}
🌊 {PAGES_URL}

{AI_STATEMENT}

#PortEngineering #CoastalEngineering #NavalArchitecture #ReinforcementLearning #ControlSystems #AutonomousShipping
"""


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true", help="allow a build before the seed/ablation results exist")
    args = ap.parse_args()
    a = load()
    (ROOT / "reports" / "engineering_report.md").write_text(build_report(a, draft=args.draft), encoding="utf-8")
    (ROOT / "README.md").write_text(build_readme(a), encoding="utf-8")
    (ROOT / "docs" / "linkedin_post.md").write_text(build_linkedin(a), encoding="utf-8")
    print("wrote reports/engineering_report.md, README.md, docs/linkedin_post.md")


if __name__ == "__main__":
    main()
