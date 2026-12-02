# Trajectory JSON Schema (version 1.0)

Written by `training/export_trajectories.py`; read by `visualization/main.js` and `experiments/generate_report_data.py`.
PPO and PID files use the **same** schema.

## `data/trajectories/manifest.json`
```json
{
  "schema_version": "1.0",
  "generated_utc": "2026-12-02T12:00:00+00:00",
  "description": "...",
  "trajectories": [
    {"file": "S4_PPO.json", "scenario_id": "S4", "scenario_label": "Wind 15 kn onshore",
     "scenario_group": "matrix", "controller": "PPO", "outcome": "success", "duration_s": 512.0}
  ]
}
```
The viewer lists whatever the manifest contains. To add trajectories, write more files and add entries; no code changes are needed.

## Trajectory file `<scenario>_<controller>.json`
| Key | Type | Content |
|---|---|---|
| `schema_version` | string | "1.0" |
| `metadata.controller` | "PPO" or "PID" | |
| `metadata.controller_config` | object | PPO: model file, SHA-256 (first 12 hex), timesteps, hyper-parameters. PID: all gains and guidance parameters |
| `metadata.model_version` | string | PPO model hash, or "pid-1.0" |
| `metadata.scenario_id`, `scenario_label`, `scenario_group` | string | e.g. "S8", "Wind 15 kn + current 1.0 kn", "matrix" |
| `metadata.environment` | object | wind speed (m/s, kn), wind direction (deg, **from**), gust intensity, current speed, current direction (deg, **toward**), wave force and period |
| `metadata.random_seed` | int | episode seed (initial state + gust sequence) |
| `metadata.simulation_timestep_s` | number | 0.25 (RK4) |
| `metadata.control_interval_s` | number | 2.0 |
| `metadata.ship` | object | name, L, B, T, mass, actuator limits |
| `metadata.berth` | object | fender line, target, safe envelope, operating area |
| `metadata.frames`, `metadata.units` | object | coordinate frames and the unit of every sample field |
| `outcome` | object | outcome (success / hard_contact / timeout / out_of_bounds / sim_error), time, impact speeds, position and heading error at contact, max speed, control effort, total reward |
| `samples` | object of equal-length arrays | one entry per control step (every 2 s) |

### `samples` fields
| Field | Unit | Meaning |
|---|---|---|
| t | s | simulation time |
| x, y | m | position of the ship's centre, North and East |
| psi | rad | heading, clockwise from North |
| u, v, r | m/s, m/s, rad/s | surge, sway, yaw rate (body frame) |
| rudder, thrust, bow_thrust, stern_thrust | rad, N, N, N | **actual** actuator states (after rate limits) |
| rudder_cmd | rad | commanded rudder |
| engine_cmd, bow_cmd, stern_cmd | −1…1 | commanded fraction of maximum (engine: fraction of max astern if < 0, of max ahead if > 0) |
| wind_speed | m/s | instantaneous wind including gust |
| distance | m | distance from the ship's centre to the berth target |

Columnar arrays (one array per field) keep the files small and fast to parse.
Non-finite numbers are written as `null`.
