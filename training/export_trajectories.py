"""
training/export_trajectories.py

Record the first N test episodes (default 5 seeds) per scenario for BOTH
controllers and write them as JSON for the Three.js viewer and the graphs.
Schema: docs/json_schema.md (schema_version 1.0).

    python training/export_trajectories.py            # uses models/ppo_berthing/selected_model.zip

Writes data/trajectories/<scenario>_<controller>_s<k>.json (k = seed index) and manifest.json.
The viewer reads manifest.json, so new files appear without code changes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from controllers.ppo_controller import PPOController  # noqa: E402
from experiments.run_comparison import DEFAULT_MODEL, load_pid_config, model_timesteps  # noqa: E402
from experiments.runner import PIDAgent, make_env, run_episode  # noqa: E402
from experiments.scenarios import SCENARIOS, TEST_SEED_START  # noqa: E402

SCHEMA_VERSION = "1.0"
SAMPLE_FIELDS = ["t", "x", "y", "psi", "u", "v", "r", "rudder", "thrust", "bow_thrust", "stern_thrust",
                 "rudder_cmd", "engine_cmd", "bow_cmd", "stern_cmd", "wind_speed", "distance"]


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def clean(v):
    if isinstance(v, float):
        return None if not math.isfinite(v) else round(v, 5)
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if hasattr(v, "item"):
        return clean(v.item())
    return v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--n-seeds", type=int, default=5)
    args = ap.parse_args()
    model_path = Path(args.model)
    out = ROOT / "data" / "trajectories"
    out.mkdir(parents=True, exist_ok=True)

    train_cfg_path = model_path.parent / "training_config.json"
    train_cfg = json.loads(train_cfg_path.read_text()) if train_cfg_path.exists() else {}
    pid_cfg = load_pid_config()
    ppo = PPOController(model_path)
    manifest = {"schema_version": SCHEMA_VERSION, "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "description": "Recorded simulator trajectories, first %d test seeds per scenario. Data only - the viewer does not simulate." % args.n_seeds,
                "trajectories": []}

    for sc, k in ((sc, k) for sc in SCENARIOS for k in range(args.n_seeds)):
        seed = TEST_SEED_START + k
        env = make_env(sc.conditions(), record=True, config=sc.env_config())
        v, p = env.vessel, env.model.p
        ship = {"name": v.name, "length_m": v.length, "beam_m": v.beam, "draft_m": v.draft,
                "mass_kg": p.mass, "max_rudder_deg": v.max_rudder_angle_deg,
                "max_thrust_ahead_N": v.max_thrust_ahead, "max_thrust_astern_N": v.max_thrust_astern,
                "max_bow_thrust_N": v.max_bow_thrust, "max_stern_thrust_N": v.max_stern_thrust}
        berth = {"fender_line": "y = 0 (North-South line), water at y < 0",
                 "target": {"x": float(env.target[0]), "y": float(env.target[1]), "heading_deg": 0.0},
                 "envelope": {"position_tol_m": env.cfg.envelope.position_tol,
                              "heading_tol_deg": math.degrees(env.cfg.envelope.heading_tol),
                              "lateral_speed_max_ms": env.cfg.envelope.lateral_speed_max,
                              "longitudinal_speed_max_ms": env.cfg.envelope.longitudinal_speed_max,
                              "yaw_rate_max_degs": math.degrees(env.cfg.envelope.yaw_rate_max)},
                 "operating_area": {"x_min": env.cfg.area_x[0], "x_max": env.cfg.area_x[1], "y_min": env.cfg.area_y_min}}
        for ctrl in ("PPO", "PID"):
            agent = ppo if ctrl == "PPO" else PIDAgent(env, pid_cfg)
            m = run_episode(env, agent, seed, sc.conditions())
            log = m.pop("log")
            conditions = m.pop("conditions")
            if ctrl == "PPO":
                ctrl_cfg = {"type": "PPO (Stable-Baselines3)", "model_file": model_path.name,
                            "model_sha256_12": file_digest(model_path),
                            "trained_timesteps": model_timesteps(model_path),
                            "training_run_total_timesteps": train_cfg.get("timesteps"), "training_seed": train_cfg.get("seed"),
                            "hyperparameters": train_cfg.get("hyperparameters")}
            else:
                ctrl_cfg = {"type": "Cascade PID + weighted least-squares thrust allocation", **pid_cfg.to_dict()}
            doc = {
                "schema_version": SCHEMA_VERSION,
                "metadata": {
                    "controller": ctrl, "controller_config": ctrl_cfg,
                    "model_version": ctrl_cfg.get("model_sha256_12", "pid-" + SCHEMA_VERSION),
                    "scenario_id": sc.sid, "scenario_label": sc.label, "scenario_group": sc.group,
                    "environment": conditions, "random_seed": seed,
                    "robustness": {"sensor_noise": sc.sensor_noise, "action_delay_steps": sc.action_delay_steps,
                                   "vessel_overrides": dict(sc.vessel_overrides), "start_ranges": sc.start},
                    "simulation_timestep_s": env.cfg.sim_dt, "control_interval_s": env.cfg.control_dt,
                    "ship": ship, "berth": berth,
                    "frames": {"earth": "NED flat-earth: x North [m], y East [m], heading clockwise from North [rad]",
                               "body": "u forward, v starboard [m/s], r clockwise [rad/s]"},
                    "units": {"t": "s", "x": "m", "y": "m", "psi": "rad", "u": "m/s", "v": "m/s", "r": "rad/s",
                              "rudder": "rad", "thrust": "N", "bow_thrust": "N", "stern_thrust": "N",
                              "rudder_cmd": "rad", "engine_cmd": "-1..1 (fraction of max astern/ahead)",
                              "bow_cmd": "-1..1", "stern_cmd": "-1..1", "wind_speed": "m/s (incl. gust)", "distance": "m"},
                },
                "outcome": {k: val for k, val in m.items() if k not in ("seed", "controller")},
                "samples": {f: [row[f] for row in log] for f in SAMPLE_FIELDS},
            }
            name = f"{sc.sid}_{ctrl}_s{k}.json"
            (out / name).write_text(json.dumps(clean(doc), separators=(",", ":")))
            manifest["trajectories"].append({"file": name, "scenario_id": sc.sid, "scenario_label": sc.label,
                                             "scenario_group": sc.group, "controller": ctrl,
                                             "seed": seed, "seed_index": k,
                                             "outcome": m["outcome"], "duration_s": round(m["time"], 1)})
            print(f"{name:<12s} {m['outcome']:<14s} t={m['time']:6.1f}s")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
