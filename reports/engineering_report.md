# AI-Powered Autonomous Ship Berthing: Reinforcement Learning versus Classical PID Control under Environmental Disturbances

*Engineering research report · educational prototype · Built with help from AI tools for code and explanations.*

## 1. Abstract

A 3-degree-of-freedom manoeuvring simulator of a hypothetical 100 m feeder vessel was built from published hydrodynamic formulas (Clarke 1983, MMG, ITTC-1957). It meets 6 of 7 IMO manoeuvring criteria (a plausibility check; it is not validated against a real ship). It was extended with wind, gust and current models. A reinforcement-learning controller (PPO, selected checkpoint after 4.50 M training steps) was compared with a cascade PID controller with thrust allocation, grid-tuned on the same training distribution. 19 scenarios × 50 paired test episodes were run. In-distribution berthing success was 88 % for PPO and 99 % for the tuned PID baseline (difference -10 percentage points, 95 % CI -12 to -9); PPO's mean impact speed at first contact was 203 % higher than PID's (95 % cluster-bootstrap CI of the improvement -329 % to -125 %; contacts only: PPO 550, PID 550 of 550 episodes). Paired McNemar tests favoured PID in 5 and PPO in 1 of 19 scenarios after Holm correction. In four harsher unseen conditions, success was 46 % (PPO) against 68 % (PID). In four robustness tests it was 40 % against 57 %. PPO was clearly better only under an unseen cross-current direction. Repeating PPO training with 3 seeds gave in-distribution test success between 85 % and 98 %, so the success gap depends on the training run, while PPO's harder and less precise contact was consistent across seeds. Retrained with a reward that pays for precise, slow contact, PPO matched the PID on success (100 % vs 99 % in-distribution), and its median contact speed fell by 52 % and its position error by 50 %. The PID still touched about 2× more gently and stopped more precisely. Because this reward was designed after inspecting test failures, it was re-tested on fresh seeds: success was 100 % vs 99 % in-distribution, 66 % vs 69 % in unseen conditions and 55 % vs 58 % in robustness tests. The model is a simplified educational prototype; shallow-water and quay effects are not modelled.

## 2. Introduction
Berthing is the slowest and most collision-prone phase of a port call. Fender systems are sized for the contact: their design energy grows with the square of the berthing velocity (PIANC, 2002), so twice the contact speed means four times the energy.

Automatic berthing is studied with two families of controllers:
* **model-based** control: autopilots and dynamic positioning with thrust allocation (Fossen, 2021);
* **reinforcement learning (RL)**, which learns a policy in a simulator.

RL can coordinate many actuators without a hand-designed strategy, but it is hard to verify. Published comparisons often use weak baselines. This project builds a transparent testbed: every assumption is labelled, the baseline is debugged and tuned before testing, and both controllers face identical, unseen episodes.

## 3. Research objective
*Can a PPO controller berth more safely, more accurately and more softly than a conventionally tuned PID controller under varying environmental disturbances?*

* **Primary outcome:** berthing success.
* **Secondary outcomes:** collision rate, impact speed at first contact, fender energy, position error, time to berth and control effort.
* **Test design:** 19 scenarios × 50 paired episodes. No result was assumed in advance.

## 4. Mathematical ship model
The vessel, **HV-100, is hypothetical**:
* L = 100 m, B = 16 m, T = 6 m, C_B = 0.70, m = 6.89 × 10⁶ kg;
* degrees of freedom: surge u, sway v and yaw rate r in a flat-Earth North–East frame.

**Equations** (Fossen, 2021):
* η̇ = R(ψ)ν
* M_RB ν̇ + C_RB(ν)ν + M_A ν̇_r + c_A(ν_r) + d(ν_r) = τ + τ_env, with ν_r = ν − ν_c the velocity relative to the water.

**Hydrodynamics**
* Added mass from Clarke et al. (1983) and Söding's surge formula.
* Damping from:
  * ITTC-1957 frictional resistance;
  * Clarke's lift derivatives, scaled with forward speed;
  * strip-theory cross-flow drag (C_d = 0.8, assumed).
* The added-mass Coriolis terms follow the MMG structure (Yasukawa & Yoshimura, 2015). Clarke's captive-test derivatives already contain the Munk moment. Adding it again through the full ideal-fluid C_A made the ship over-shoot a 10/10 zig-zag by 104° (MMG form: 6.4°). This error was found by the validation trials and is now a regression test.

**Actuators**
* MMG rudder with propeller slipstream.
* Thrust from −72 to +120 kN.
* Bow and stern tunnel thrusters (±50 kN, ±35 kN), with effectiveness falling with speed.
* Saturation and rate limits on every actuator; rudder rate 2.32°/s (SOLAS).
* The stern thruster stands in for tug assistance, which is not modelled.

**Integration and checks**
* RK4 at 0.25 s. A test confirms 4th-order convergence.
* Invalid states stop the run; they are never clipped.
* IMO (2002) trials: 6 of 7 criteria met:
  * advance 4.22 L, tactical diameter 4.50 L;
  * 10/10 zig-zag overshoots 6.4° and 9.0°.
  * The crash stop fails: 17.9 L against 15 L. The ship has low resistance and a speed-independent astern thrust.
* Low-speed **implementation check** (verification, not validation): a thruster-driven sideways translation reaches 0.490 m/s against 0.506 m/s from the same cross-flow formula. This confirms the code implements the formula correctly; it says nothing about whether the formula is right for a real ship. Section 9.7 varies the uncertain coefficients instead.

Full derivation: `docs/model_derivation.md`.

## 5. Environmental disturbance modelling
* **Wind:** quasi-static coefficient model on the apparent wind (form after Fossen, 2021; coefficients and areas assumed), plus seeded 10 % gusts (Ornstein–Uhlenbeck).
* **Current:** uniform, through the relative velocity. Tests verify Galilean invariance.
* **Waves:** a zero-mean periodic force, used in one test only.
* **Directions:** wind is given *from*, current *toward*.

## 6. Control methodology
**Berthing task**
* Start: 420–550 m south and 32–62 m off the berth line, at 1.2–2.0 m/s.
* Finish: berth starboard side to a straight quay.
* Success is judged at the first hull-corner contact with the fender line and requires all of:
  * along-quay error ≤ 10 m;
  * heading error ≤ 5°;
  * lateral speed ≤ 0.15 m/s;
  * longitudinal speed ≤ 0.20 m/s;
  * yaw rate ≤ 0.2°/s.
* Any other contact is a collision.

**Common interface.** Both controllers command rudder, propeller, bow and stern thrusters every 2 s, with identical limits and the same measured state.

**PID baseline**
* Line-of-sight guidance with crab-angle compensation, a braking speed profile, and a slow final lateral approach.
* PID loops for speed, heading and lateral motion, with anti-windup.
* Weighted least-squares thrust allocation.
* Gains from pole placement, then a grid search over 72 configurations × 40 training-distribution episodes. The selected configuration reached 95 % success on its tuning seeds.
* The PID always plans with the *nominal* ship model. Design details: `docs/controllers.md`.

## 7. PPO training method
* **Algorithm:** PPO (Schulman et al., 2017) in Stable-Baselines3 (Raffin et al., 2021), on a Gymnasium environment (Towers et al., 2024).
* **Network:** two 256-unit tanh layers each for policy and value.
* **Hyper-parameters:** γ = 0.995, GAE λ = 0.95, clip 0.2, learning rate 3×10⁻⁴ decayed linearly, 8 × 1024 steps per update, 5 × 10⁶ steps, seed 0.
* **Training conditions:** random wind 0–17 kn from any direction, current 0–1.1 kn within ±45° of the quay axis, random start states.

**Reward**
* Progress shaping in potential-based form, using the undiscounted difference Φ(s′) − Φ(s). Ng et al. (1999) prove policy invariance only when the shaping uses the agent's discount, so this is a **heuristic**. It was chosen because the discounted form paid a "stop and wait" policy a positive return.
* Penalties for overspeed against distance, fast closing on the quay, effort and actuator oscillation.
* Terminal reward: success +10 to +15; collision, leaving the area or timeout −10 to −20.
* A unit test verifies that the outcomes rank in that order.

**Model selection.** The candidates were every 0.5 M-step checkpoint, the in-training best model (chosen on seeds 900000–900029) and the final model. They were scored on 100 *different* selection seeds (910000–910099), and the best was tested. All of these seeds are disjoint from the test seeds.

## 8. Experimental setup
**Scenarios**
* Matrix S1–S8 from the brief:
  * onshore wind 0–15 kn from 270°;
  * current 0.5–1.0 kn toward 030°, which sets the ship onto the quay;
  * combinations of the two.
* Wind direction D1–D3: head, tail and offshore wind.
* Outside the training distribution:
  * U1–U4: stronger wind, stronger current, both combined, and waves;
  * R1–R4:
    * a closer, faster and angled start;
    * a pure onshore cross-current toward 090°;
    * plant mismatch: +20 % displacement, −20 % rudder area, C_d 1.2;
    * sensor noise with a 2 s actuator delay.
* These are proposed test conditions, not verified operating limits.

**Episodes.** 50 per scenario on test seeds 20000–20049, never used for training, model selection or tuning. The same seed gives the same start state and gusts for both controllers, so the results are **paired**.

**Statistics**
* Wilson intervals for rates and t-intervals for means.
* Exact McNemar test per scenario for success, with raw and Holm-adjusted p-values.
* Pooled numbers reuse seeds across scenarios, so their 95 % intervals come from a cluster bootstrap over seed IDs (2000 resamples).
* Impact speed exists only for contacts, so episodes without contact are always reported alongside it.
* With 50 episodes, a success rate near 50 % is uncertain by about ±14 percentage points.


## 9. Results

All numbers below are generated by `experiments/run_comparison.py` and inserted by `reports/build_documents.py`.
Test seeds 20000–20049; 50 paired episodes per scenario and controller.

### 9.1 Training and model selection
The training run lasted 5,000,000 steps (seed 0, 103 min on 8 CPU cores).
On the 30 fixed validation seeds, success during training ranged from 0 % to 90 % (maximum at 4.75 M steps). It did not increase monotonically: see Fig. 11. The 12 candidates (every 0.5 M-step checkpoint, `best_model.zip` chosen by the in-training callback on seeds 900000–900029, and `final_model.zip`) were then re-scored on 100 *different* selection seeds (910000–910099). Rule: highest success on 100 validation seeds, then lowest collision rate, then lowest impact speed. The selected model is `ppo_4500000_steps.zip`, trained for **4.50 M steps**.

**Training-seed variance.** The same procedure was repeated with 3 training seeds: train for 5 M steps, select a checkpoint on the selection seeds, then evaluate the frozen model on the 550 in-distribution test episodes.

| Training seed | Selected model | Selection success | Test success | Test collision | Median impact [m/s] | Position error, successes [m] |
|---|---|---|---|---|---|---|
| 0 | `ppo_4500000_steps.zip` (4.50 M) | 85 % | 88 % | 12 % | 0.105 | 4.4 |
| 1 | `final_model.zip` (5.00 M) | 94 % | 85 % | 15 % | 0.090 | 4.3 |
| 2 | `final_model.zip` (5.00 M) | 89 % | 98 % | 2 % | 0.100 | 3.6 |

Test success ranged from **85 % to 98 %** across training seeds. With n = 3, this is reported as a range, not a confidence interval. PID needs no training, so it has no seed spread.

![Training](figures/fig11_training.png)

### 9.2 Primary outcome: berthing success
| Scenario group | PPO success [95 % CI] | PID success [95 % CI] | Collision PPO / PID | PPO − PID [95 % CI] |
|---|---|---|---|---|
| In-distribution (S1–S8, D1–D3) | 88 % [87, 89] | 99 % [98, 99] | 12 % / 1 % | -10 pp [-12, -9] |
| Unseen conditions (U1–U4) | 46 % [42, 50] | 68 % [64, 70] | 54 % / 32 % | -22 pp [-26, -17] |
| Robustness tests (R1–R4) | 40 % [36, 46] | 57 % [54, 61] | 60 % / 43 % | -16 pp [-21, -12] |

Intervals: cluster bootstrap over the 50 seed IDs. Each seed appears in every scenario, so the pooled episodes are not independent. The interval therefore resamples whole seeds, instead of treating every episode as an independent trial.

Paired exact McNemar tests on success, one per scenario (19 tests):
* raw p < 0.05: PID better in 6 scenarios, PPO better in 1;
* after Holm correction: PID better in 5 scenarios, PPO better in 1.

Full per-scenario tests are in `data/results/paired_tests.csv`.

### 9.3 Secondary outcomes (in-distribution)
| Metric | PPO | PID |
|---|---|---|
| Episodes with quay contact / without | 550 / 0 | 550 / 0 |
| Impact speed, all contacts: mean [95 % CI] [m/s] | 0.131 [0.112, 0.154] | 0.043 [0.032, 0.056] |
| Impact speed, all contacts: median (IQR) [m/s] | 0.105 (0.080–0.119) | 0.025 (0.022–0.028) |
| Fender energy ½(m+m_A)v_lat²: mean [95 % CI] [kJ] | 46.3 [42.3, 51.3] | 5.7 [3.7, 8.4] |
| Fender energy: median (IQR) [kJ] | 37.1 (18.6–57.3) | 3.2 (2.5–4.1) |
| Impact speed, successful berthings: mean [95 % CI] [m/s] | 0.099 [0.096, 0.100] | 0.025 [0.024, 0.025] |
| Along-quay position error, successes: mean [95 % CI] [m] | 4.44 [4.29, 4.57] | 0.45 [0.41, 0.48] |
| Time to berth, successes: mean [95 % CI] [s] | 488 [484, 493] | 512 [505, 520] |
| Control effort [∫ normalised actuator² dt] | 381 | 386 |

**Impact-speed improvement** = (PID − PPO)/PID × 100:
* over all contacts: -203 % [-329, -125] (cluster-bootstrap CI);
* over successful berthings only: -297 %;
* position error of successful berthings: -894 %, i.e. PPO's mean error was 9.9× PID's.

A negative improvement means PPO was worse.

All intervals are cluster-bootstrap intervals over seed IDs. Impact speed is heavy-tailed: a few hard collisions dominate the mean, so the median and IQR are also shown, and ratios of means (such as the improvement % below) should be read with that in mind. Impact speed exists only for episodes that touched the quay, so it must be read together with the success and contact counts. The metrics are deliberately **not** merged into one score.

### 9.4 Failure modes (all scenarios)
| Group | Ctrl | Success | Collision | Timeout | Left area | Collisions by violated criterion |
|---|---|---|---|---|---|---|
| matrix | PPO | 345 | 55 | 0 | 0 | position 55, heading 7, lateral_speed 20, longitudinal_speed 10, yaw_rate 2 |
| matrix | PID | 392 | 8 | 0 | 0 | position 8, heading 8, lateral_speed 3, longitudinal_speed 8, yaw_rate 4 |
| direction | PPO | 140 | 10 | 0 | 0 | position 10, longitudinal_speed 6 |
| direction | PID | 150 | 0 | 0 | 0 | – |
| unseen | PPO | 92 | 108 | 0 | 0 | position 104, heading 54, lateral_speed 43, longitudinal_speed 63, yaw_rate 2 |
| unseen | PID | 135 | 65 | 0 | 0 | position 65, heading 65, lateral_speed 61, longitudinal_speed 65, yaw_rate 64 |
| robustness | PPO | 81 | 119 | 0 | 0 | position 115, heading 33, lateral_speed 59, longitudinal_speed 71, yaw_rate 2 |
| robustness | PID | 114 | 86 | 0 | 0 | position 86, heading 71, lateral_speed 80, longitudinal_speed 86, yaw_rate 86 |

### 9.5 Key figures
![Trajectories](figures/fig01_trajectories.png)
![Success](figures/fig08_success_rate.png)
![Impact distribution](figures/fig12_impact_distribution.png)

Fig. 1 shows the tracks of one episode, with the final 150 s drawn to scale. Fig. 8 shows the success rate per scenario with Wilson intervals. Fig. 12 plots every individual contact, so outliers hidden by the means stay visible. The per-scenario table and the remaining figures are in Appendix A.

![Braking](figures/fig13_braking.png)

Fig. 13 tests the overshoot explanation of Section 10.2 directly. It plots the speed along the quay against the distance still to go, for the first five test episodes of S8 and R3.

### 9.6 Reward ablation: testing the explanation for PPO's imprecision
PPO was retrained with a reward whose success bonus falls steeply with position error and contact speed
(`PRECISION_REWARD` in `simulation/environment.py`; 3.00 M steps). Everything else was unchanged.
Both models were selected and tested the same way, on the in-distribution test episodes:

| Model | Steps | Success | Collision | Median impact [m/s] | Position error, successes [m] | Time to berth [s] |
|---|---|---|---|---|---|---|
| PPO, default reward (main run) | 4.50 M | 88 % | 12 % | 0.105 | 4.4 | 488 |
| PPO, precision reward (seed 0) | 3.00 M | 100 % | 0 % | 0.050 | 2.2 | 468 |
| PID (for reference) | – | 99 % | 1 % | 0.025 | 0.4 | 512 |

The decision rule was written into the build script before the precision model was evaluated: a reduction of at least 30 % in position error *and* a lower median impact counts as support. The project was not under version control at that time, so a reader cannot verify this order of events. Position error fell by 50 % and median impact speed by 52 %. This **supports** the hypothesis: when the reward pays for precision and softness, PPO becomes more precise and softer. In this run, much of its earlier imprecision came from the reward, not from the learning method itself.

Outside the training distribution, the precision-reward model reached 66 % success in U1–U4 and 56 % in R1–R4. For comparison, the default-reward PPO reached 46 % and 40 %, and the PID 68 % and 57 %.

**Caveats.**
* The precision reward was designed *after* looking at PPO's failure modes on the test seeds (20000–20049), and was then scored on the same seeds. Its numbers in this table are therefore optimistic. Section 9.8 re-tests it on fresh seeds that no decision ever used.
* The precision reward was trained only once. With the default reward, success varied by 85 %–98 % across training seeds, so one run can swing by more than 10 percentage points.
* The training budgets differ (3.0 M vs 4.5 M steps for the selected checkpoints).

The ablation is evidence about the cause of PPO's behaviour, not a replacement for the main comparison, which was pre-specified with the default reward.

### 9.7 Sensitivity to uncertain physical parameters
Four assumed coefficients were changed one at a time in the simulated plant, while both controllers were left unchanged. Scenarios were chosen where at least one controller is neither at 0 % nor at 100 %; 50 test episodes each. Success, PPO / PID:

| Plant variant | S4 PPO / PID | S8 PPO / PID | D1 PPO / PID | U2 PPO / PID | R3 PPO / PID |
|---|---|---|---|---|---|
| bow_thruster_half_speed = 1 | 100 % / 100 % | 0 % / 4 % | 96 % / 100 % | 0 % / 2 % | 0 % / 92 % |
| bow_thruster_half_speed = 2 | 92 % / 100 % | 0 % / 100 % | 58 % / 100 % | 50 % / 100 % | 30 % / 100 % |
| crossflow_drag_coefficient = 0.6 | 94 % / 100 % | 0 % / 84 % | 78 % / 100 % | 36 % / 76 % | 4 % / 100 % |
| crossflow_drag_coefficient = 1 | 94 % / 100 % | 0 % / 84 % | 82 % / 100 % | 18 % / 58 % | 12 % / 100 % |
| nominal plant | 92 % / 100 % | 0 % / 84 % | 80 % / 100 % | 28 % / 70 % | 12 % / 100 % |
| rudder_hull_interaction = 0.2 | 94 % / 100 % | 0 % / 84 % | 78 % / 100 % | 20 % / 70 % | 10 % / 100 % |
| rudder_hull_interaction = 0.4 | 94 % / 100 % | 0 % / 84 % | 80 % / 100 % | 30 % / 70 % | 16 % / 100 % |
| wake_fraction = 0.15 | 96 % / 100 % | 0 % / 86 % | 80 % / 100 % | 32 % / 72 % | 24 % / 100 % |
| wake_fraction = 0.35 | 100 % / 100 % | 0 % / 84 % | 78 % / 100 % | 20 % / 68 % | 4 % / 100 % |

* PID was at least as successful as PPO in 45 of 45 scenario-variant cells.
* The PID − PPO margin ranged from +0 to +100 percentage points.
* The largest single change was `bow_thruster_half_speed` = 1, which moved PID's success in S8 by -80 percentage points.

The same variants were repeated for the precision-reward model PPO* in S8, D1, R3 (the PID column repeats the PID results above):

| Plant variant | S8 PPO* / PID | D1 PPO* / PID | R3 PPO* / PID |
|---|---|---|---|
| nominal plant | 100 % / 84 % | 100 % / 100 % | 100 % / 100 % |
| crossflow_drag_coefficient = 0.6 | 100 % / 84 % | 100 % / 100 % | 100 % / 100 % |
| crossflow_drag_coefficient = 1 | 100 % / 84 % | 100 % / 100 % | 100 % / 100 % |
| bow_thruster_half_speed = 1 | 58 % / 4 % | 100 % / 100 % | 96 % / 92 % |
| bow_thruster_half_speed = 2 | 100 % / 100 % | 100 % / 100 % | 100 % / 100 % |
| wake_fraction = 0.15 | 100 % / 86 % | 100 % / 100 % | 100 % / 100 % |
| wake_fraction = 0.35 | 98 % / 84 % | 100 % / 100 % | 100 % / 100 % |
| rudder_hull_interaction = 0.2 | 100 % / 84 % | 100 % / 100 % | 100 % / 100 % |
| rudder_hull_interaction = 0.4 | 100 % / 84 % | 100 % / 100 % | 100 % / 100 % |

Of 27 cells, PPO* was more successful in 9, the PID in 0, and they tied in 18 (PID − PPO* margin -54 to +0 percentage points). Where the varied coefficient makes the ship harder to control, the precision-reward PPO lost less success than the PID. The PPO* ≈ PID headline therefore holds for the nominal coefficients only; with less bow-thruster authority it would favour PPO*.

In R3, which is itself a plant-mismatch scenario, the varied parameter is applied on top of R3's own changes; for C_d it replaces R3's value of 1.2. The direction of the comparison was stable across these variants, but its *size* depends on the assumed coefficients, and individual scenario results are conditional on them. With 50 episodes per cell, differences below about 20 percentage points are within noise.

### 9.8 Confirmatory re-test on fresh seeds
To remove the test-set reuse described in 9.6, all three frozen controllers were re-run on seeds 30000–30049, with 50 paired episodes in every scenario. These seeds were reserved after the ablation and used for nothing else. PPO is the headline model and PPO* the precision-reward model; nothing was re-tuned.

| Success [95 % Wilson CI] | PPO | PPO* | PID | PPO − PID, pp [95 % seed-bootstrap CI]; Holm p | PPO* − PID, pp [95 % CI]; Holm p |
|---|---|---|---|---|---|
| In-distribution (S1–S8, D1–D3) | 88 % [85–91 %] | 100 % [99–100 %] | 99 % [97–99 %] | -10 [-12, -9]; p < 0.001 | +1 [+0, +2]; p = 0.3 |
| Unseen (U1–U4) | 46 % [40–53 %] | 66 % [59–72 %] | 69 % [62–75 %] | -22 [-27, -18]; p < 0.001 | -3 [-7, +2]; p = 0.3 |
| Robustness (R1–R4) | 37 % [31–44 %] | 55 % [48–61 %] | 58 % [52–65 %] | -21 [-26, -17]; p < 0.001 | -4 [-7, -1]; p = 0.11 |

| Contact quality | PPO median impact [m/s] | PPO* | PID | PPO* − PID median impact [95 % seed-bootstrap CI] | PPO position error, successes [m] | PPO* | PID |
|---|---|---|---|---|---|---|---|
| In-distribution (S1–S8, D1–D3) | 0.104 | 0.051 | 0.025 | +0.026 [+0.024, +0.028] | 4.4 | 2.2 | 0.4 |
| Unseen (U1–U4) | 0.143 | 0.114 | 0.050 | +0.063 [+0.055, +0.075] | 5.5 | 3.7 | 0.7 |
| Robustness (R1–R4) | 0.158 | 0.053 | 0.061 | -0.008 [-0.025, +0.005] | 3.2 | 2.0 | 0.7 |

On fresh seeds, PPO* and the PID could not be told apart on in-distribution success: the interval for the difference includes zero. Judged by the 95 % seed-bootstrap interval of the median contact-speed difference, the PID touched the quay more gently in the in-distribution and unseen groups; there was no clear difference in the robustness group. The PID stopped closer to the target in every group. In the robustness group, the bootstrap interval for PPO* − PID success excludes zero (-4 pp) but the Holm-corrected permutation test does not (p = 0.11), so PPO* was within about 4 percentage points of the PID there. 

**Statistics.** Each seed appears in every scenario of a group, so scenario-seed pairs are not independent. Intervals are therefore cluster bootstraps over the 50 seeds, and p-values come from a sign-flip permutation test on the per-seed mean success difference (20 000 permutations). For each comparison, Holm's correction is applied over the three groups. Per-scenario McNemar tests (Appendix A) remain valid, because within one scenario the seeds are independent. These fresh-seed results are the confirmatory numbers for PPO*; the numbers in 9.6 are exploratory.


## 10. Discussion

### 10.1 Answer to the research question
**With the pre-specified default reward, no. With a precision reward, PPO matched the PID on in-distribution success and came within about 4 percentage points of it outside the training range, but the PID still stopped more accurately and, in most conditions, touched more gently.** With the default reward, the tuned PID succeeded at least as often as PPO in every in-distribution scenario, and touched the quay more gently. In calm water, for example:

| Calm water (S1) | PPO | PID |
|---|---|---|
| Lateral contact speed | 0.084 m/s | 0.022 m/s |
| Position error of successful berthings | 4.2 m | 0.4 m |
| Time to berth | 509 s | 518 s |

With the pre-specified default reward, PPO's only consistent advantage was **speed**.

**What depends on the training run, and what does not.** Repeating PPO training with 3 seeds changed its in-distribution success considerably, from 85 % to 98 %; the best seed came close to the PID. The *quality* of PPO's berthings was consistent across seeds:
* median contact speed 0.090–0.105 m/s, against 0.025 m/s for the PID;
* position error 3.6–4.4 m, against 0.45 m.

So the success-rate gap is partly a matter of training luck, while the PID's advantage in softness and precision is robust.

**The answer depends strongly on the reward, though (Section 9.6).** Retrained with a reward that pays for precise, slow contact, PPO reached:
* 100 % in-distribution success, with 0 % collisions;
* a median contact speed of 0.050 m/s, against 0.025 m/s for the PID;
* a position error of 2.2 m, against 0.45 m.

It matched the PID on success, but the PID stayed softer and more precise. That reward was designed after inspecting test-set failures, so Section 9.8 repeats the comparison on fresh seeds. Those are the confirmatory numbers.

**A caveat on the PID's near-perfect score.** It depends on assumed coefficients. Section 9.7 shows that changing one assumed thruster coefficient can move the success rate in a single scenario by tens of percentage points. Both controllers' results hold only for this hypothetical vessel.

### 10.2 Why the PID was softer and more accurate (hypothesis tested in 9.6: supported)
**The PID's design** stops the ship abreast of the berth and closes the last metres at a few cm/s, with integral action removing steady drift.

**PPO was only given the success envelope.**
* Any contact below 0.15 m/s within ±10 m counts as success.
* The quality bonus falls by only about 0.1 reward units per metre of position error, small next to the +10 success bonus.
* The time penalty and progress shaping reward finishing early.

**Hypothesis:** PPO learned to touch sooner, faster and less precisely because that is what the reward paid for. Section 9.6 tests this by retraining with a reward that pays for precision. Of PPO's 55 matrix-scenario collisions:
* 55 broke the **position** tolerance;
* 10 broke the **longitudinal-speed** limit, meaning the ship was still moving along the quay;
* 20 broke the lateral-speed limit.

(A collision can break several criteria at once.) The position tolerance is involved in nearly all of PPO's collisions.

**What the head-wind and combined scenarios show.** The largest in-distribution gaps were:
* D1, head wind 15 kn: PPO 80 %, PID 100 %;
* S8, 15 kn + 1.0 kn: PPO 0 %, PID 84 %.

The episode data show two different failure patterns (negative = short of the target).
* **A systematic bias pushed over the tolerance (D1, S4).** Even PPO's *successful* calm-water berthings had a mean signed position error of -4.2 m. In D1, its 10 collisions had a mean signed error of -11.1 m, at a gentle lateral speed of 0.054 m/s. In S4 the mean was -10.4 m. These were soft berthings in the wrong place: the bias, plus a little extra drift from the wind, crossed the 10 m limit.
* **Overshoot with a following current plus strong wind (S8).** The current toward 030° has a component *along* the quay, in the ship's direction of travel. Most of PPO's 50 collisions in S8 happened *past* the target, with a median signed error of 20.3 m: the ship was carried beyond the berth before it stopped. The same current without wind (S6) was handled well (98 % success), so it is the *combination* of current and 15 kn onshore wind that PPO had not learned to manage. Fig. 13 shows the mechanism directly: PPO approaches noticeably faster than the PID and is still moving at several tenths of a metre per second when it reaches the target position, while the PID is almost stopped. PPO brakes too late for these conditions. The same overshoot appears under plant mismatch (R3, a 20 % heavier ship with more momentum), with a median of 14.2 m.

The PID first stops abreast of the berth and then moves sideways, so it is insensitive to both patterns. These are observations about *how* PPO failed. *Why* its policy behaves that way is the hypothesis above.

**The ablation (9.6) supports the hypothesis, under its pre-registered rule.** If supported, the main engineering lesson is: a learning controller optimises the reward, not the intent. If accuracy and softness matter more than speed, the reward must say so, for example with a bonus that falls steeply with error and contact speed, or by requiring a "settled" ship before contact counts.

### 10.3 Where PPO did better
**R2, the pure onshore cross-current (toward 090°, outside the training directions).** PPO succeeded in 50 % of episodes against 14 % (McNemar p = 2.8e-04).
* The PID's guidance assumes drift mainly along its path. Its crab compensation and lateral profile cannot hold the ship off against a steady set straight onto the quay.
* A plausible but untested explanation is that PPO, coordinating all four actuators without a fixed path, held the ship off better.

**A fixed design can fail abruptly outside the conditions it was designed for; a learned policy can degrade more gracefully.**

### 10.4 Robustness and generalisation
**Strong onshore wind.** At 15 kn (S4), near the 17 kn training edge, PPO reached 92 % and the PID 100 %. The difference is not significant after Holm correction. At 22 kn (U1): PPO 56 %, PID 100 %. The PID's integral action compensates any steady force short of saturation. A plausible but untested reason for PPO's drop is that training sampled wind speed and direction uniformly, so strong winds from one particular direction were rare.

**Plant mismatch (R3).** PID 100 %, PPO 12 %. The data show that PPO's R3 failures were overshoots (10.2, Fig. 13). A plausible but untested explanation is that its policy implicitly learned the stopping behaviour of the nominal ship, while the PID closes a feedback loop on the measured along-quay speed and position, so a heavier ship simply makes it brake a little later.

**Noise and a 2 s delay (R4).** Both stayed high: PPO 100 %, PID 100 %.

**Beyond the ship's capability.** Both failed every episode of U3 (20 kn + 1.3 kn). With the model's own formulas, the steady onshore force at rest is about 61 kN (33 kN wind + 28 kN current). That is 71 % of the 85 kN combined thruster capacity at rest, and the thrusters lose effectiveness as soon as the ship moves. Little capacity is therefore left to stop a ship that is already drifting sideways. Without tugs this is probably impossible for any controller, so U3 (and R1, below) are floor cases: they say little about the *difference* between the controllers. R1, the close fast start, defeated both (PPO 0 %, PID 14 %). **Neither design can abort an approach safely; a real system would need that.**

### 10.5 Practicality
* **PPO** needed about 1.7 h of CPU training per run plus model selection. Its validation success rose, fell and recovered before peaking late (Fig. 11), so the tested model partly reflects that selection step. Seed variance is in Section 9.1.
* **The PID** needed minutes of grid search. Every action it takes can be traced to a gain, a set-point or an allocation rule, and stability and saturation can be analysed with standard tools. Verifying a neural policy is still a research problem.

### 10.6 What this means in a real port
Contact speed and fender energy size the fender system and limit damage to the quay (PIANC, 2002). Here, the conventional controller kept them well inside the envelope, while the learning controller berthed faster but harder and less precisely.

The results argue for **classical, verifiable control as the backbone, with learning used where fixed designs break down**, such as unusual set directions or actuator faults. Two possible forms:
* a PID or model-predictive controller with a learned correction;
* a learned policy whose reward encodes the PID's virtues.

All of this holds only for this hypothetical ship, deep-water hydrodynamics, perfect sensing in most scenarios and one main training run (Section 11).


### 10.7 Reward ranking robustness check
This is not a policy-sensitivity study. Each of the 13 reward weights was scaled ×0.5 and ×2 without retraining, and four reference behaviours were re-scored on 10 seeds. The intended ranking (tuned berthing > aggressive berthing > waiting or drifting) held in 27/27 variants. This shows the reward signal does not hinge on one lucky weight. It says nothing about whether a policy *retrained* with other weights would behave differently, which was not tested because each retraining takes hours.

## 11. Limitations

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


## 12. Conclusion

Under the tested conditions (in-distribution scenarios), berthing success was 88 % for PPO and 99 % for the tuned PID baseline (difference -10 percentage points, 95 % CI -12 to -9); PPO's mean impact speed at first contact was 203 % higher than PID's (95 % cluster-bootstrap CI of the improvement -329 % to -125 %; contacts only: PPO 550, PID 550 of 550 episodes). Paired McNemar tests favoured PID in 5 and PPO in 1 of 19 scenarios after Holm correction. PPO kept at least 90 % success in onshore winds up to 15 knots (scenarios S1–S4). Repeating PPO training with 3 seeds gave in-distribution test success between 85 % and 98 %, so the success gap depends on the training run, while PPO's harder and less precise contact was consistent across seeds. Retrained with a reward that pays for precise, slow contact, PPO matched the PID on success (100 % vs 99 % in-distribution), and its median contact speed fell by 52 % and its position error by 50 %. The PID still touched about 2× more gently and stopped more precisely. Because this reward was designed after inspecting test failures, it was re-tested on fresh seeds: success was 100 % vs 99 % in-distribution, 66 % vs 69 % in unseen conditions and 55 % vs 58 % in robustness tests. 

The research question is answered for this simulator only, and the answer depends on the metric (Sections 9–10). Success, collisions, impact speed, accuracy and robustness must be read together, not merged into one number.

Future work, in order:
* add shallow-water and quay effects;
* train with more seeds and tune PPO's hyper-parameters with the same budget as the PID;
* measure retrained-policy sensitivity to the reward weights;
* add residual and air resistance and a rudder stall model;
* validate the hydrodynamics against published free-running model tests (e.g. the SIMMAN KVLCC2 benchmark).


## 13. References

1. Clarke, D., Gedling, P. & Hine, G. (1983). The application of manoeuvring criteria in hull design using linear theory. *Transactions of the Royal Institution of Naval Architects*, 125, 45–68.
2. Fossen, T. I. (2021). *Handbook of Marine Craft Hydrodynamics and Motion Control* (2nd ed.). Wiley.
3. Hoerner, S. F. (1965). *Fluid-Dynamic Drag*. Published by the author, Midland Park, NJ.
4. IMO (2002). Resolution MSC.137(76): Standards for Ship Manoeuvrability. International Maritime Organization.
5. ITTC (1957). Proceedings of the 8th International Towing Tank Conference (ITTC-1957 model–ship correlation line).
6. Molland, A. F. & Turnock, S. R. (2007). *Marine Rudders and Control Surfaces*. Butterworth-Heinemann.
7. Molland, A. F., Turnock, S. R. & Hudson, D. A. (2017). *Ship Resistance and Propulsion* (2nd ed.). Cambridge University Press.
8. Ng, A. Y., Harada, D. & Russell, S. (1999). Policy invariance under reward transformations: theory and application to reward shaping. *Proc. 16th International Conference on Machine Learning (ICML)*, 278–287.
9. PIANC (2002). *Guidelines for the Design of Fender Systems: 2002*. Report of Working Group 33, Maritime Navigation Commission.
10. Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M. & Dormann, N. (2021). Stable-Baselines3: reliable reinforcement learning implementations. *Journal of Machine Learning Research*, 22(268), 1–8.
11. Schulman, J., Moritz, P., Levine, S., Jordan, M. & Abbeel, P. (2016). High-dimensional continuous control using generalized advantage estimation. *ICLR 2016*. arXiv:1506.02438.
12. Schulman, J., Wolski, F., Dhariwal, P., Radford, A. & Klimov, O. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.
13. Towers, M. et al. (2024). Gymnasium: a standard interface for reinforcement learning environments. arXiv:2407.17032.
14. Yasukawa, H. & Yoshimura, Y. (2015). Introduction of MMG standard method for ship maneuvering predictions. *Journal of Marine Science and Technology*, 20(1), 37–52.

> Formulas were reproduced mainly through Fossen (2021). Check page-level details against the originals before formal citation.


## Appendix A. Per-scenario results and further figures

With 50 episodes per scenario, a difference in success rate between the controllers is only reliably detectable in a single scenario when it is larger than about 20 percentage points. The Holm-corrected paired tests in `data/results/paired_tests.csv` say which differences are significant.

Values: mean ± half-width of 95 % confidence interval (t-distribution); success CI: Wilson.

| Scenario | Ctrl | Success % [95 % CI] | Collision % | Impact speed, all contacts [m/s] | Lateral impact [m/s] | Position error, successes [m] | Time to berth [s] | Effort |
|---|---|---|---|---|---|---|---|---|
| S1 Calm | PPO | 100 [93-100] | 0 | 0.097 ± 0.006 | 0.084 ± 0.007 | 4.21 ± 0.44 | 509 ± 6 | 427 ± 9 |
| S1 Calm | PID | 100 [93-100] | 0 | 0.024 ± 0.001 | 0.022 ± 0.001 | 0.38 ± 0.05 | 518 ± 9 | 376 ± 28 |
| S2 Wind 5 kn onshore | PPO | 100 [93-100] | 0 | 0.107 ± 0.005 | 0.089 ± 0.005 | 3.75 ± 0.36 | 502 ± 5 | 431 ± 10 |
| S2 Wind 5 kn onshore | PID | 100 [93-100] | 0 | 0.024 ± 0.001 | 0.022 ± 0.001 | 0.40 ± 0.05 | 514 ± 8 | 367 ± 27 |
| S3 Wind 10 kn onshore | PPO | 100 [93-100] | 0 | 0.075 ± 0.012 | 0.064 ± 0.011 | 5.18 ± 0.35 | 507 ± 5 | 417 ± 8 |
| S3 Wind 10 kn onshore | PID | 100 [93-100] | 0 | 0.024 ± 0.001 | 0.021 ± 0.001 | 0.43 ± 0.05 | 510 ± 9 | 368 ± 29 |
| S4 Wind 15 kn onshore | PPO | 92 [81-97] | 8 | 0.091 ± 0.004 | 0.074 ± 0.004 | 7.97 ± 0.35 | 457 ± 4 | 362 ± 7 |
| S4 Wind 15 kn onshore | PID | 100 [93-100] | 0 | 0.026 ± 0.001 | 0.022 ± 0.001 | 0.51 ± 0.05 | 503 ± 8 | 366 ± 27 |
| S5 Current 0.5 kn | PPO | 100 [93-100] | 0 | 0.092 ± 0.003 | 0.064 ± 0.007 | 4.61 ± 0.36 | 512 ± 6 | 377 ± 6 |
| S5 Current 0.5 kn | PID | 100 [93-100] | 0 | 0.026 ± 0.001 | 0.022 ± 0.001 | 0.53 ± 0.04 | 501 ± 8 | 297 ± 21 |
| S6 Current 1.0 kn | PPO | 98 [90-100] | 2 | 0.105 ± 0.083 | 0.058 ± 0.005 | 2.37 ± 0.54 | 479 ± 4 | 394 ± 14 |
| S6 Current 1.0 kn | PID | 100 [93-100] | 0 | 0.025 ± 0.001 | 0.021 ± 0.001 | 0.57 ± 0.06 | 499 ± 9 | 409 ± 12 |
| S7 Wind 10 kn + current 0.5 kn | PPO | 100 [93-100] | 0 | 0.087 ± 0.010 | 0.077 ± 0.011 | 3.88 ± 0.64 | 494 ± 6 | 401 ± 6 |
| S7 Wind 10 kn + current 0.5 kn | PID | 100 [93-100] | 0 | 0.026 ± 0.001 | 0.022 ± 0.001 | 0.57 ± 0.05 | 500 ± 9 | 338 ± 21 |
| S8 Wind 15 kn + current 1.0 kn | PPO | 0 [0-7] | 100 | 0.391 ± 0.178 | 0.117 ± 0.021 | - | - | 381 ± 31 |
| S8 Wind 15 kn + current 1.0 kn | PID | 84 [71-92] | 16 | 0.228 ± 0.135 | 0.041 ± 0.015 | 0.59 ± 0.09 | 504 ± 12 | 493 ± 33 |
| D1 Head wind 15 kn | PPO | 80 [67-89] | 20 | 0.167 ± 0.009 | 0.058 ± 0.004 | 5.23 ± 1.04 | 464 ± 7 | 256 ± 24 |
| D1 Head wind 15 kn | PID | 100 [93-100] | 0 | 0.024 ± 0.001 | 0.021 ± 0.001 | 0.38 ± 0.05 | 517 ± 8 | 380 ± 30 |
| D2 Tail wind 15 kn | PPO | 100 [93-100] | 0 | 0.106 ± 0.005 | 0.057 ± 0.003 | 4.33 ± 0.58 | 472 ± 5 | 316 ± 12 |
| D2 Tail wind 15 kn | PID | 100 [93-100] | 0 | 0.024 ± 0.001 | 0.021 ± 0.001 | 0.36 ± 0.05 | 521 ± 10 | 385 ± 27 |
| D3 Offshore wind 15 kn | PPO | 100 [93-100] | 0 | 0.119 ± 0.007 | 0.073 ± 0.005 | 3.28 ± 0.62 | 479 ± 7 | 425 ± 28 |
| D3 Offshore wind 15 kn | PID | 100 [93-100] | 0 | 0.023 ± 0.001 | 0.022 ± 0.001 | 0.23 ± 0.05 | 550 ± 14 | 470 ± 25 |
| U1 Wind 22 kn onshore (unseen) | PPO | 56 [42-69] | 44 | 0.146 ± 0.007 | 0.108 ± 0.006 | 6.29 ± 0.78 | 407 ± 8 | 360 ± 8 |
| U1 Wind 22 kn onshore (unseen) | PID | 100 [93-100] | 0 | 0.042 ± 0.008 | 0.039 ± 0.008 | 0.81 ± 0.10 | 482 ± 10 | 500 ± 23 |
| U2 Current 1.4 kn (unseen) | PPO | 28 [17-42] | 72 | 0.357 ± 0.156 | 0.074 ± 0.017 | 6.47 ± 1.71 | 436 ± 11 | 346 ± 22 |
| U2 Current 1.4 kn (unseen) | PID | 70 [56-81] | 30 | 0.497 ± 0.198 | 0.102 ± 0.025 | 0.93 ± 0.09 | 472 ± 11 | 433 ± 40 |
| U3 Wind 20 kn + current 1.3 kn (unseen) | PPO | 0 [0-7] | 100 | 2.034 ± 0.076 | 0.230 ± 0.027 | - | - | 135 ± 13 |
| U3 Wind 20 kn + current 1.3 kn (unseen) | PID | 0 [0-7] | 100 | 1.661 ± 0.047 | 0.411 ± 0.027 | - | - | 197 ± 7 |
| U4 Wind 10 kn + waves (unseen) | PPO | 100 [93-100] | 0 | 0.075 ± 0.012 | 0.064 ± 0.012 | 5.15 ± 0.35 | 507 ± 5 | 417 ± 8 |
| U4 Wind 10 kn + waves (unseen) | PID | 100 [93-100] | 0 | 0.025 ± 0.001 | 0.022 ± 0.001 | 0.44 ± 0.05 | 510 ± 8 | 366 ± 29 |
| R1 Different start: closer, faster, angled (unseen) | PPO | 0 [0-7] | 100 | 2.275 ± 0.062 | 0.290 ± 0.031 | - | - | 62 ± 7 |
| R1 Different start: closer, faster, angled (unseen) | PID | 14 [7-26] | 86 | 1.456 ± 0.169 | 0.356 ± 0.059 | 0.35 ± 0.12 | 456 ± 22 | 193 ± 21 |
| R2 Cross-current 0.7 kn toward 090 (unseen direction) | PPO | 50 [37-63] | 50 | 0.545 ± 0.205 | 0.113 ± 0.025 | 4.62 ± 1.11 | 510 ± 9 | 377 ± 40 |
| R2 Cross-current 0.7 kn toward 090 (unseen direction) | PID | 14 [7-26] | 86 | 1.455 ± 0.173 | 0.327 ± 0.055 | 0.11 ± 0.04 | 601 ± 22 | 316 ± 38 |
| R3 Plant mismatch: +20 % mass, -20 % rudder, Cd 1.2 | PPO | 12 [6-24] | 88 | 0.134 ± 0.012 | 0.084 ± 0.005 | 8.78 ± 0.61 | 505 ± 11 | 420 ± 6 |
| R3 Plant mismatch: +20 % mass, -20 % rudder, Cd 1.2 | PID | 100 [93-100] | 0 | 0.026 ± 0.001 | 0.020 ± 0.001 | 0.62 ± 0.07 | 505 ± 9 | 396 ± 22 |
| R4 Sensor noise + 2 s actuator delay | PPO | 100 [93-100] | 0 | 0.103 ± 0.012 | 0.072 ± 0.010 | 3.40 ± 0.64 | 473 ± 6 | 392 ± 6 |
| R4 Sensor noise + 2 s actuator delay | PID | 100 [93-100] | 0 | 0.053 ± 0.006 | 0.041 ± 0.005 | 0.76 ± 0.11 | 476 ± 9 | 474 ± 17 |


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
