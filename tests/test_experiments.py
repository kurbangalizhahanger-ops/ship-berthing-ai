"""tests/test_experiments.py - statistics code, robustness options, JSON schema, regression tests."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.metrics import cluster_bootstrap, holm, improvement, mean_ci, paired_tests, wilson
from experiments.runner import PIDAgent, make_env, run_episode
from experiments.scenarios import SCENARIO_BY_ID, SCENARIOS
from simulation.environment import BerthingEnv, EnvConfig
from simulation.ship_model import ActuatorCommand, ActuatorState, ShipModel, simulate

ROOT = Path(__file__).resolve().parents[1]
DEG = math.pi / 180


# ---------------------------------------------------------------- statistics
def test_wilson_known_values():
    lo, hi = wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)
    lo, hi = wilson(0, 50)
    assert lo == 0.0 and hi == pytest.approx(0.0713, abs=1e-3)


def test_mean_ci_matches_t_interval():
    m, s, h, n = mean_ci([1.0, 2.0, 3.0, 4.0])
    assert (m, n) == (2.5, 4)
    assert h == pytest.approx(3.182446 * s / 2.0, rel=1e-5)     # t_{0.975,3} = 3.1824


def test_holm_adjustment():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5]) == [0.5]


def test_improvement_sign_and_nan():
    assert improvement(0.2, 0.1) == pytest.approx(50.0)
    assert improvement(0.1, 0.2) == pytest.approx(-100.0)
    assert math.isnan(improvement(float("nan"), 0.1))


def _toy_df():
    rows = []
    for seed in range(20):
        for sc in ("A", "B"):
            for ctrl, ok in (("PPO", seed % 2 == 0), ("PID", True)):
                rows.append({"seed": seed, "scenario": sc, "controller": ctrl, "success": ok, "collision": not ok,
                             "outcome": "success" if ok else "hard_contact",
                             "resultant_impact_speed": 0.05 if ok else 0.3, "lateral_impact_speed": 0.04,
                             "fender_energy_kJ": 10.0, "position_error": 1.0, "time": 500.0})
    return pd.DataFrame(rows)


def test_paired_mcnemar_counts_discordant_pairs():
    t = paired_tests(_toy_df())
    assert list(t["pid_only_success"]) == [10, 10] and list(t["ppo_only_success"]) == [0, 0]
    assert t["mcnemar_p"].iloc[0] == pytest.approx(2 * 0.5 ** 10, rel=1e-6)
    assert "mcnemar_p_holm" in t


def test_cluster_bootstrap_is_deterministic_and_brackets_point():
    df = _toy_df()
    a, b = cluster_bootstrap(df, n_boot=300, seed=1), cluster_bootstrap(df, n_boot=300, seed=1)
    assert a == b
    sd = a["success_diff"]
    assert sd["point"] == pytest.approx(-0.5)
    assert sd["ci_low"] <= sd["point"] <= sd["ci_high"]


# ---------------------------------------------------------------- robustness options
def test_robustness_options_off_by_default_do_not_change_episode():
    """Adding noise/delay infrastructure must not change default episodes (seed-for-seed)."""
    a, b = BerthingEnv(), BerthingEnv(EnvConfig(sensor_noise=False, action_delay_steps=0))
    oa, _ = a.reset(seed=7)
    ob, _ = b.reset(seed=7)
    assert np.array_equal(oa, ob)


def test_sensor_noise_changes_measurement_not_truth():
    clean, noisy = BerthingEnv(), BerthingEnv(EnvConfig(sensor_noise=True))
    clean.reset(seed=3)
    noisy.reset(seed=3)
    assert np.allclose(clean.model.eta, noisy.model.eta)               # same true start state
    assert not np.allclose(clean.meas[:2], noisy.meas[:2])             # different measured position
    assert abs(noisy.meas[0] - noisy.model.eta[0]) < 5.0               # but noise is small
    assert noisy.state_dict()["x"] == pytest.approx(noisy.meas[0])     # PID sees the same noisy value


def test_action_delay_holds_commands_one_step():
    env = BerthingEnv(EnvConfig(action_delay_steps=1))
    env.reset(seed=0)
    T0 = env.model.actuators.thrust
    env.step(np.array([0.0, -1.0, 0.0, 0.0]))       # full astern requested ...
    assert env.model.actuators.thrust == pytest.approx(T0)   # ... but the old command is still applied
    env.step(np.array([0.0, -1.0, 0.0, 0.0]))
    assert env.model.actuators.thrust < T0


def test_vessel_override_changes_plant_but_pid_keeps_nominal_model():
    sc = SCENARIO_BY_ID["R3"]
    env = make_env(sc.conditions(), config=sc.env_config())
    assert env.vessel.block_coefficient == pytest.approx(0.84)
    agent = PIDAgent(env)
    assert agent.ctrl.model.vessel.block_coefficient == pytest.approx(0.70)


def test_all_scenarios_build():
    for sc in SCENARIOS:
        env = make_env(sc.conditions(), config=sc.env_config())
        obs, _ = env.reset(seed=20000, options={"scenario": sc.conditions()})
        assert obs.shape == (BerthingEnv.OBS_DIM,) and np.all(np.isfinite(obs))


def test_reward_prefers_berthing_over_waiting_in_calm_water():
    """Robust version: calm water, where the tuned PID is known to succeed."""
    sc = SCENARIO_BY_ID["S1"]
    env = make_env(sc.conditions(), config=sc.env_config())

    class Stop:
        name = "stop"
        def reset(self): pass
        def act(self, o, e): return np.array([0, -1.0 if e.model.nu[0] > 0.05 else 0.0, 0, 0])

    pid = run_episode(env, PIDAgent(env), 20000, sc.conditions())
    wait = run_episode(env, Stop(), 20000, sc.conditions())
    assert pid["success"] and pid["total_reward"] > wait["total_reward"] + 10


# ---------------------------------------------------------------- physics regression
def _zigzag_first_overshoot(form: str) -> float:
    m = ShipModel(dt=0.2, added_mass_coriolis=form)
    T = m.vessel.max_thrust_ahead
    m.reset(nu=[7.0, 0, 0], actuators=ActuatorState(0, T, 0))
    sign = {"s": 1.0}

    def cmd(s):
        if sign["s"] > 0 and s["psi"] >= 10 * DEG:
            sign["s"] = -1.0
        elif sign["s"] < 0 and s["psi"] <= -10 * DEG:
            sign["s"] = 1.0
        return ActuatorCommand(sign["s"] * 10 * DEG, T, 0.0)

    h = simulate(m, cmd, 250.0)
    psi = np.degrees(h["psi"])
    i1 = int(np.argmax(psi >= 10))
    i2 = i1 + int(np.argmax(psi[i1:] <= -10)) if np.any(psi[i1:] <= -10) else len(psi)
    return float(psi[i1:i2].max() - 10)


def test_regression_double_counted_munk_moment():
    """The Milestone-2 bug: Fossen's full ideal-fluid C_A on top of Clarke derivatives counts the
    Munk moment twice and makes the ship violently unstable. The MMG form must stay well-behaved."""
    assert _zigzag_first_overshoot("mmg") < 12.0
    assert _zigzag_first_overshoot("full_ideal_fluid") > 50.0


def test_low_speed_lateral_translation_matches_crossflow_balance():
    m = ShipModel(dt=0.25)
    p, v = m.p, m.vessel
    F = 50e3
    Iz, w = p.M[2, 2], 0.05

    def cmd(s):
        N = -Iz * (w ** 2 * s["psi"] + 1.8 * w * s["r"])
        F_b = (N - p.x_stern_thruster * F) / (p.x_bow_thruster - p.x_stern_thruster)
        eta = m.bow_thruster_effectiveness(s["u"])
        return ActuatorCommand(0.0, 0.0, F_b / eta, (F - F_b) / eta)

    h = simulate(m, cmd, 900.0)
    k = 0.5 * m.fluid.rho_water * v.draft * v.crossflow_drag_coefficient * v.length
    assert h["v"][-1] == pytest.approx(math.sqrt(F / k), rel=0.05)


# ---------------------------------------------------------------- data schema
TRAJ = ROOT / "data" / "trajectories"


@pytest.mark.skipif(not (TRAJ / "manifest.json").exists(), reason="no exported trajectories yet")
def test_trajectory_json_schema():
    man = json.loads((TRAJ / "manifest.json").read_text())
    assert man["schema_version"] == "1.0" and man["trajectories"]
    required_meta = {"controller", "controller_config", "model_version", "scenario_id", "environment", "random_seed",
                     "simulation_timestep_s", "control_interval_s", "ship", "berth", "units"}
    fields = {"t", "x", "y", "psi", "u", "v", "r", "rudder", "thrust", "bow_thrust", "stern_thrust",
              "rudder_cmd", "engine_cmd", "bow_cmd", "stern_cmd", "wind_speed", "distance"}
    for entry in man["trajectories"][:6]:
        doc = json.loads((TRAJ / entry["file"]).read_text())
        assert required_meta <= set(doc["metadata"])
        assert set(doc["samples"]) == fields
        n = len(doc["samples"]["t"])
        assert n > 2 and all(len(doc["samples"][k]) == n for k in fields)
        assert np.all(np.diff(doc["samples"]["t"]) > 0)
        assert doc["outcome"]["outcome"] in {"success", "hard_contact", "timeout", "out_of_bounds", "sim_error"}
        assert set(doc["metadata"]["units"]) == fields


def test_u3_capacity_tokens_have_physical_signs():
    """Both the wind and the current in U3 push the ship ONTO the quay (+East): forces must be positive."""
    sys.path.insert(0, str(ROOT))
    from reports.build_documents import capacity_tokens
    wind_y, cur_y, cap = capacity_tokens()["_u3"]
    assert wind_y > 0 and cur_y > 0
    assert 0 < (wind_y + cur_y) / cap < 1.5


def test_sensitivity_keeps_scenario_plant_changes():
    """Regression: varying one parameter must not erase R3's own plant mismatch."""
    from experiments.parameter_sensitivity import plant_config
    sc = SCENARIO_BY_ID["R3"]
    env = make_env(sc.conditions(), config=plant_config(sc, "wake_fraction", 0.15))
    assert env.vessel.block_coefficient == pytest.approx(0.84) and env.vessel.wake_fraction == pytest.approx(0.15)
    env = make_env(sc.conditions(), config=plant_config(sc, "nominal", None))
    assert env.vessel.block_coefficient == pytest.approx(0.84)
