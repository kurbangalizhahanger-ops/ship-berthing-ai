"""tests/test_environment.py - Gymnasium API, berthing envelope, reward ordering, PID baseline."""

import math

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from controllers.pid_controller import PID
from experiments.runner import PIDAgent, make_env, run_episode
from simulation.environment import BerthingEnv
from simulation.ship_model import ActuatorCommand, ActuatorState

DEG = math.pi / 180


def test_gymnasium_api():
    check_env(BerthingEnv(), skip_render_check=True)


def test_reset_is_deterministic_for_a_seed():
    a, b = BerthingEnv(), BerthingEnv()
    oa, _ = a.reset(seed=123)
    ob, _ = b.reset(seed=123)
    assert np.array_equal(oa, ob)
    for _ in range(50):
        act = np.array([0.2, 0.1, -0.3, 0.4])
        ra = a.step(act)
        rb = b.step(act)
        assert np.array_equal(ra[0], rb[0]) and ra[1] == rb[1]


def test_action_command_roundtrip():
    env = BerthingEnv()
    env.reset(seed=0)
    for a in ([0.5, 0.7, -0.2, 0.1], [-1, -1, 1, -1], [0, 0, 0, 0]):
        assert np.allclose(env.command_to_action(env.action_to_command(np.array(a))), a)


def _place(env, x, y, psi, u=0.0, v=0.0, r=0.0):
    env.model.reset(eta=[x, y, psi], nu=[u, v, r], actuators=ActuatorState())


def test_gentle_parallel_contact_is_success():
    env = BerthingEnv()
    env.reset(seed=0)
    _place(env, 0.0, -8.0 + 0.001, 0.0, v=0.08)       # starboard side at the fender line, 0.08 m/s
    c = env._check_contact()
    assert c is not None and c["success"]


def test_fast_contact_is_collision():
    env = BerthingEnv()
    env.reset(seed=0)
    _place(env, 0.0, -8.0 + 0.001, 0.0, v=0.4)
    c = env._check_contact()
    assert c is not None and not c["success"]


def test_contact_outside_berth_zone_is_collision():
    env = BerthingEnv()
    env.reset(seed=0)
    _place(env, -60.0, -8.0 + 0.001, 0.0, v=0.05)      # gentle, but 60 m short of the berth
    c = env._check_contact()
    assert c is not None and not c["success"]


def test_angled_contact_is_collision():
    env = BerthingEnv()
    env.reset(seed=0)
    _place(env, 0.0, -20.0, 12 * DEG, v=0.0)
    pos, _ = env.corner_states()
    shift = -pos[:, 1].max() - 0.001
    _place(env, 0.0, -20.0 + shift + 0.002, 12 * DEG, v=0.05)
    c = env._check_contact()
    assert c is not None and not c["success"]          # heading error 12 deg > 5 deg


def test_no_contact_when_clear():
    env = BerthingEnv()
    env.reset(seed=0)
    _place(env, 0.0, -30.0, 0.0)
    assert env._check_contact() is None and env.corner_gap() == pytest.approx(22.0)


def test_pid_asymmetric_limits():
    pid = PID(kp=1.0, out_min=-0.6, out_max=1.0)
    assert pid.update(5.0, 0.1) == 1.0 and pid.update(-5.0, 0.1) == -0.6


def test_pid_anti_windup():
    pid = PID(kp=1.0, ki=1.0, out_limit=1.0)
    for _ in range(1000):
        pid.update(10.0, 0.1)           # saturated for a long time
    assert pid.integral < 2.0           # integral did not wind up to ~1000
    out = pid.update(-1.0, 0.1)
    assert out < 1.0                    # recovers immediately when the error reverses
