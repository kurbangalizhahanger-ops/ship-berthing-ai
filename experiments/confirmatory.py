"""
experiments/confirmatory.py

Confirmatory test on FRESH seeds 30000-30049. No design decision in this project ever
used these seeds: they were reserved after the reward ablation, which was designed after
looking at failure modes on the main test seeds (20000-20049). Re-testing on new seeds
removes that test-set reuse.

Controllers (all frozen, nothing re-tuned):
  PID        tuned gains from controllers/pid_tuned.json
  PPO        default reward, models/ppo_berthing/selected_model.zip (the headline model)
  PPO*       precision reward, the checkpoint picked on the selection seeds
             (models/ppo_precision/final_model.zip, see data/results/reward_ablation.json)

Every scenario (S1-S8, D1-D3, U1-U4, R1-R4), 50 paired episodes each.

    python experiments/confirmatory.py
Writes data/results/confirmatory_episodes.csv and data/results/confirmatory.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.metrics import cluster_bootstrap, holm, paired_tests, wilson  # noqa: E402
from experiments.run_comparison import load_pid_config  # noqa: E402
from experiments.scenarios import SCENARIOS  # noqa: E402

CONFIRM_SEED_START = 30_000
MODELS = {"PPO": ROOT / "models" / "ppo_berthing" / "selected_model.zip"}
GROUPS = {"in_distribution": ("matrix", "direction"), "unseen": ("unseen",), "robustness": ("robustness",)}


def precision_model() -> Path:
    abl = json.loads((ROOT / "data" / "results" / "reward_ablation.json").read_text())
    return ROOT / "models" / "ppo_precision" / abl["ablation_runs"][0]["selected"]


def run_job(job: tuple) -> list[dict]:
    sid, ctrl, model, n = job
    from controllers.ppo_controller import PPOController
    from experiments.runner import PIDAgent, make_env, run_episode
    from experiments.scenarios import SCENARIO_BY_ID
    sc = SCENARIO_BY_ID[sid]
    env = make_env(sc.conditions(), config=sc.env_config())          # default task definition for everyone
    agent = PIDAgent(env, load_pid_config()) if ctrl == "PID" else PPOController(model)
    rows = []
    for i in range(n):
        m = run_episode(env, agent, CONFIRM_SEED_START + i, sc.conditions())
        m.update(controller=ctrl, scenario=sid, group=sc.group)
        rows.append({k: v for k, v in m.items() if k not in ("log", "conditions", "error")})
    return rows


def compare(df: pd.DataFrame, ppo: str) -> dict:
    """PPO variant vs PID on the same seeds: per group success (Wilson), McNemar (Holm over
    scenarios), cluster-bootstrap CI of the paired success difference and contact speed."""
    d = df[df["controller"].isin([ppo, "PID"])].copy()
    d["controller"] = d["controller"].replace({ppo: "PPO"})
    tests = paired_tests(d)
    out = {"per_scenario": tests.to_dict(orient="records"), "groups": {}}
    for g, members in GROUPS.items():
        dg = d[d["group"].isin(members)]
        boot = cluster_bootstrap(dg, n_boot=2000, seed=1)
        block = {}
        for c in ("PPO", "PID"):
            x = dg[dg["controller"] == c]
            k, n = int(x["success"].sum()), len(x)
            contact = x[x["outcome"].isin(["success", "hard_contact"])]
            succ = x[x["success"]]
            block[c] = {"episodes": n, "success_rate": k / n, "success_ci": wilson(k, n),
                        "collision_rate": float(x["collision"].mean()),
                        "median_impact_speed": float(contact["resultant_impact_speed"].median()) if len(contact) else None,
                        "mean_position_error_success": float(succ["position_error"].abs().mean()) if len(succ) else None}
        # The same seed appears in every scenario of a group, so scenario-seed pairs are NOT independent.
        # Test at the level of the independent unit (the seed): per seed, the mean paired success
        # difference over the group's scenarios; sign-flip permutation test of its mean.
        a = dg[dg["controller"] == "PPO"].set_index(["scenario", "seed"])
        b = dg[dg["controller"] == "PID"].set_index(["scenario", "seed"])
        idx = a.index.intersection(b.index)
        n10 = int((a.loc[idx, "success"] & ~b.loc[idx, "success"]).sum())
        n01 = int((~a.loc[idx, "success"] & b.loc[idx, "success"]).sum())
        diff = (a.loc[idx, "success"].astype(float) - b.loc[idx, "success"].astype(float)).groupby(level="seed").mean().to_numpy()
        rng = np.random.default_rng(7)
        obs = abs(diff.mean())
        flips = rng.choice([-1.0, 1.0], size=(20000, len(diff)))
        p_perm = float((np.sum(np.abs((flips * diff).mean(axis=1)) >= obs - 1e-12) + 1) / (20000 + 1))
        # median contact speed difference (PPO - PID) with a cluster bootstrap over seeds
        seeds = np.array(sorted(dg["seed"].unique()))
        by_seed = {s: x for s, x in dg.groupby("seed")}

        def med_diff(d):
            c = d[d["outcome"].isin(["success", "hard_contact"])]
            mp, mq = c[c.controller == "PPO"]["resultant_impact_speed"].median(), c[c.controller == "PID"]["resultant_impact_speed"].median()
            return mp - mq
        bs = [med_diff(pd.concat([by_seed[s] for s in rng.choice(seeds, size=len(seeds), replace=True)])) for _ in range(2000)]
        block["paired"] = {"pairs": len(idx), "seeds": len(diff), "ppo_only_success": n10, "pid_only_success": n01,
                           "seed_permutation_p": p_perm,
                           "success_diff": boot["success_diff"], "PPO_impact": boot["PPO_impact"], "PID_impact": boot["PID_impact"],
                           "median_impact_diff": {"point": float(med_diff(dg)), "ci_low": float(np.nanpercentile(bs, 2.5)),
                                                  "ci_high": float(np.nanpercentile(bs, 97.5))}}
        out["groups"][g] = block
    ps = [out["groups"][g]["paired"]["seed_permutation_p"] for g in GROUPS]
    for g, padj in zip(GROUPS, holm(ps)):
        out["groups"][g]["paired"]["seed_permutation_p_holm"] = padj
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stats-only", action="store_true", help="recompute statistics from the saved episodes")
    ap.add_argument("--extra-model", nargs=2, action="append", default=[], metavar=("NAME", "PATH"),
                    help="evaluate another frozen PPO model on the same seeds and append it (e.g. a second training seed)")
    args = ap.parse_args()
    models = {**MODELS, "PPO*": precision_model()}
    out = ROOT / "data" / "results"
    if args.stats_only:
        df = pd.read_csv(out / "confirmatory_episodes.csv")
    else:
        jobs = [(s.sid, c, str(models.get(c, "")), args.episodes) for s in SCENARIOS for c in ("PID", "PPO", "PPO*")]
        with ProcessPoolExecutor(args.workers) as ex:
            rows = [r for chunk in ex.map(run_job, jobs) for r in chunk]
        df = pd.DataFrame(rows)
    if args.extra_model:
        with ProcessPoolExecutor(args.workers) as ex:
            for name, path in args.extra_model:
                models[name] = Path(path)
                df = df[df.controller != name]
                jobs = [(s.sid, name, str(ROOT / path), args.episodes) for s in SCENARIOS]
                df = pd.concat([df, pd.DataFrame([r for chunk in ex.map(run_job, jobs) for r in chunk])], ignore_index=True)
    df.to_csv(out / "confirmatory_episodes.csv", index=False)
    args.episodes = int(df.groupby(["scenario", "controller"]).size().iloc[0])
    res = {"description": "confirmatory re-test on fresh seeds never used for any design decision",
           "seeds": [CONFIRM_SEED_START, CONFIRM_SEED_START + args.episodes - 1],
           "episodes_per_scenario": args.episodes,
           "models": {k: str(Path(v).relative_to(ROOT)).replace("\\", "/") for k, v in models.items()},
           "PPO_vs_PID": compare(df, "PPO"), "PPOstar_vs_PID": compare(df, "PPO*"),
           "extra": {name: compare(df, name) for name in sorted(set(df.controller) - {"PID", "PPO", "PPO*"})}}
    (out / "confirmatory.json").write_text(json.dumps(res, indent=2, default=float))
    for name in ("PPO_vs_PID", "PPOstar_vs_PID"):
        for g, b in res[name]["groups"].items():
            print(f"{name:15s} {g:16s} PPO {b['PPO']['success_rate']:.2f}  PID {b['PID']['success_rate']:.2f}  "
                  f"diff {b['paired']['success_diff']['point']:+.2f} [{b['paired']['success_diff']['ci_low']:+.2f}, "
                  f"{b['paired']['success_diff']['ci_high']:+.2f}]  seed-perm p_holm {b['paired']['seed_permutation_p_holm']:.3g}  "
                  f"median impact PPO {b['PPO']['median_impact_speed']}  PID {b['PID']['median_impact_speed']}")


if __name__ == "__main__":
    main()
