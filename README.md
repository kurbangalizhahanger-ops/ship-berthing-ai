# AI Ship Berthing Simulator

**AI-Powered Autonomous Ship Berthing System: a comparison of reinforcement learning (PPO) and classical PID control under environmental disturbances**

[Live 3D demo](https://kurbangalizhahanger-ops.github.io/ship-berthing-ai/) · [Engineering report](reports/engineering_report.md) · [Model derivation](docs/model_derivation.md) · [Interview prep](docs/interview_prep.md)

Built with help from AI tools for code and explanations.

![Fig. 1](reports/figures/fig01_trajectories.png)

## Overview
This is an undergraduate-level engineering research project. It contains:
* a 3-degree-of-freedom ship manoeuvring simulator of a **hypothetical** 100 m feeder vessel (HV-100);
* a Gymnasium berthing environment with wind, gusts and current;
* two controllers: a cascade **PID** controller with thrust allocation, and a **PPO** reinforcement-learning agent;
* a paired statistical comparison over 19 scenarios × 50 episodes, including out-of-distribution and robustness tests;
* a browser-based 3D replay console (Three.js) that only plays back recorded data.

**Research question:** can a reinforcement-learning controller achieve safer, more accurate and softer berthing than a conventionally tuned PID controller under varying environmental disturbances?

## Results (measured on test seeds 20000–20049)
| Berthing success | PPO | PPO* (precision reward) | PID |
|---|---|---|---|
| In-distribution scenarios | 88 % [85–91 %] | 100 % | 99 % [97–99 %] |
| Unseen conditions (U1–U4) | 46 % | 66 % | 68 % |
| Robustness tests (R1–R4) | 40 % | 56 % | 57 % |
| Collision rate, in-distribution | 12 % | 0 % | 1 % |
| Median impact speed at contact, in-distribution | 0.105 m/s | 0.050 m/s | 0.025 m/s |

> Under the tested conditions (in-distribution scenarios), berthing success was 88 % for PPO and 99 % for the tuned PID baseline (difference -10 percentage points, 95 % CI -12 to -9); PPO's mean impact speed at first contact was 203 % higher than PID's (95 % cluster-bootstrap CI of the improvement -329 % to -125 %; contacts only: PPO 550, PID 550 of 550 episodes). Paired McNemar tests favoured PID in 5 and PPO in 1 of 19 scenarios after Holm correction.

* **Training luck:** PPO trained with 3 different seeds reached 85 %–98 % in-distribution success; the table shows the pre-specified seed-0 run.
* **PPO\*** was retrained with a reward that pays for precise, slow contact. That reward was designed after looking at test failures, so it was re-tested on fresh seeds: 100 % vs 99 % (PID) in-distribution, 66 % vs 69 % unseen, 55 % vs 58 % robustness (report Section 9.8).

The intervals in brackets are 95 % Wilson intervals. The pooled comparison uses a cluster bootstrap over seeds. The per-scenario table, failure modes and a discussion of *why* the controllers differ are in the [report](reports/engineering_report.md).

## Main features
* **Physics:**
  * Fossen vectorial model with MMG-structured added-mass terms;
  * Clarke (1983) derivatives, ITTC-57 resistance and strip-theory cross-flow drag;
  * MMG rudder with propeller slipstream; bow and stern thrusters whose effectiveness falls with speed;
  * saturation and rate limits; RK4 integration.
* **Validation:**
  * 65 automated tests, covering conventions, energy dissipation, Galilean invariance in current, RK4 order, the berthing envelope, reward ordering, statistics code, the JSON schema, and a regression test for the double-counted Munk moment;
  * IMO MSC.137(76) trials: 6 of 7 criteria met;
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

PPO training used Stable-Baselines3 with an MLP of 2×256 units; the run lasted 5,000,000 steps (seed 0). The test model `ppo_4500000_steps.zip` (4.50 M steps) was chosen on validation seeds only.

## How to reproduce
```bash
python -m venv .venv && .venv\Scripts\activate           # macOS/Linux: source .venv/bin/activate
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
