"""
experiments/scenarios.py

Test scenarios. These are PROPOSED TEST CONDITIONS, not verified operating limits.

Geometry reminder: the quay runs North-South on the ship's starboard side
(East); the ship berths heading North (000 deg).
    Wind  FROM 270 = onshore cross-wind (pushes the ship onto the quay)
    Wind  FROM 090 = offshore cross-wind (pushes the ship away)
    Wind  FROM 000 = head wind,  FROM 180 = tail wind (at the final heading)
    Current TOWARD 030 = flood current along the quay with a 30 deg onshore set
                         (0.5 of its speed pushes toward the quay)
All wind scenarios include 10 % gusts (as in training).

Training covered wind 0-17 kn from any direction and current 0-1.1 kn within
+/-45 deg of the quay axis, without waves, with perfect sensing, no delay, the nominal
vessel and start states x0 -550..-420 m, y0 -70..-40 m, psi0 -5..10 deg, u0 1.2..2.0 m/s.
"Unseen" (U) and "robustness" (R) scenarios lie outside that distribution.
R3 raises displacement by 20 % (C_B 0.70 -> 0.84, which also changes added mass and
damping), cuts rudder area by 20 % and raises cross-flow drag to 1.2 (a crude
stand-in for shallower water). Both controllers keep their nominal design.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional

from simulation.disturbances import KNOT, EnvironmentConditions
from simulation.environment import EnvConfig, TrainingRanges

DEG = math.pi / 180.0
TEST_SEED_START = 20_000      # test seeds 20000.. are used by nothing else
N_TEST_EPISODES = 50


@dataclass(frozen=True)
class Scenario:
    sid: str
    label: str
    group: str                 # "matrix", "direction", "unseen", "robustness"
    wind_kn: float = 0.0
    wind_from_deg: float = 270.0
    current_kn: float = 0.0
    current_to_deg: float = 30.0
    wave_force_N: float = 0.0
    # robustness options (see simulation/environment.py EnvConfig)
    start: Optional[dict] = None          # overrides of the start-state ranges
    sensor_noise: bool = False
    action_delay_steps: int = 0
    vessel_overrides: tuple = ()

    def env_config(self) -> EnvConfig:
        cfg = EnvConfig()
        ranges = replace(TrainingRanges(), **self.start) if self.start else cfg.ranges
        return replace(cfg, ranges=ranges, sensor_noise=self.sensor_noise,
                       action_delay_steps=self.action_delay_steps, vessel_overrides=self.vessel_overrides)

    def conditions(self) -> EnvironmentConditions:
        return EnvironmentConditions(
            wind_speed=self.wind_kn * KNOT, wind_direction=self.wind_from_deg * DEG,
            gust_intensity=0.10 if self.wind_kn > 0 else 0.0,
            current_speed=self.current_kn * KNOT, current_direction=self.current_to_deg * DEG,
            wave_force_amplitude=self.wave_force_N, wave_period=8.0, wave_direction=270 * DEG,
        )


SCENARIOS = [
    # ---- experimental matrix (from the project brief) ----
    Scenario("S1", "Calm", "matrix"),
    Scenario("S2", "Wind 5 kn onshore", "matrix", wind_kn=5),
    Scenario("S3", "Wind 10 kn onshore", "matrix", wind_kn=10),
    Scenario("S4", "Wind 15 kn onshore", "matrix", wind_kn=15),
    Scenario("S5", "Current 0.5 kn", "matrix", current_kn=0.5),
    Scenario("S6", "Current 1.0 kn", "matrix", current_kn=1.0),
    Scenario("S7", "Wind 10 kn + current 0.5 kn", "matrix", wind_kn=10, current_kn=0.5),
    Scenario("S8", "Wind 15 kn + current 1.0 kn", "matrix", wind_kn=15, current_kn=1.0),
    # ---- wind direction ----
    Scenario("D1", "Head wind 15 kn", "direction", wind_kn=15, wind_from_deg=0),
    Scenario("D2", "Tail wind 15 kn", "direction", wind_kn=15, wind_from_deg=180),
    Scenario("D3", "Offshore wind 15 kn", "direction", wind_kn=15, wind_from_deg=90),
    # ---- outside the training distribution (generalisation) ----
    Scenario("U1", "Wind 22 kn onshore (unseen)", "unseen", wind_kn=22),
    Scenario("U2", "Current 1.4 kn (unseen)", "unseen", current_kn=1.4),
    Scenario("U3", "Wind 20 kn + current 1.3 kn (unseen)", "unseen", wind_kn=20, current_kn=1.3),
    Scenario("U4", "Wind 10 kn + waves (unseen)", "unseen", wind_kn=10, wave_force_N=30e3),
    # ---- robustness: geometry, direction, plant mismatch, sensing (all outside training) ----
    Scenario("R1", "Different start: closer, faster, angled (unseen)", "robustness", wind_kn=10, current_kn=0.5,
             start={"x0": (-400.0, -340.0), "y0": (-42.0, -30.0), "psi0": (8 * DEG, 15 * DEG), "u0": (2.0, 2.3)}),
    Scenario("R2", "Cross-current 0.7 kn toward 090 (unseen direction)", "robustness", current_kn=0.7, current_to_deg=90),
    Scenario("R3", "Plant mismatch: +20 % mass, -20 % rudder, Cd 1.2", "robustness", wind_kn=10, current_kn=0.5,
             vessel_overrides=(("block_coefficient", 0.84), ("rudder_area", 8.0), ("crossflow_drag_coefficient", 1.2))),
    Scenario("R4", "Sensor noise + 2 s actuator delay", "robustness", wind_kn=10, current_kn=0.5,
             sensor_noise=True, action_delay_steps=1),
]
SCENARIO_BY_ID = {s.sid: s for s in SCENARIOS}
