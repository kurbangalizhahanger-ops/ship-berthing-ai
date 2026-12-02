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
* **Test design:** {{N_SCEN}} scenarios × {{N_EPS}} paired episodes. No result was assumed in advance.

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
* The added-mass Coriolis terms follow the MMG structure (Yasukawa & Yoshimura, 2015). Clarke's captive-test derivatives already contain the Munk moment. Adding it again through the full ideal-fluid C_A made the ship over-shoot a 10/10 zig-zag by {{MUNK_OVERSHOOT}}° (MMG form: {{MMG_OVERSHOOT}}°). This error was found by the validation trials and is now a regression test.

**Actuators**
* MMG rudder with propeller slipstream.
* Thrust from −72 to +120 kN.
* Bow and stern tunnel thrusters (±50 kN, ±35 kN), with effectiveness falling with speed.
* Saturation and rate limits on every actuator; rudder rate 2.32°/s (SOLAS).
* The stern thruster stands in for tug assistance, which is not modelled.

**Integration and checks**
* RK4 at 0.25 s. A test confirms 4th-order convergence.
* Invalid states stop the run; they are never clipped.
* IMO (2002) trials: {{IMO_WITHIN}} of {{IMO_TOTAL}} criteria met:
  * advance {{ADVANCE}} L, tactical diameter {{TACTICAL}} L;
  * 10/10 zig-zag overshoots {{Z10_1}}° and {{Z10_2}}°.
  * The crash stop fails: {{CRASH}} L against 15 L. The ship has low resistance and a speed-independent astern thrust.
* Low-speed **implementation check** (verification, not validation): a thruster-driven sideways translation reaches {{LAT_SIM}} m/s against {{LAT_ANA}} m/s from the same cross-flow formula. This confirms the code implements the formula correctly; it says nothing about whether the formula is right for a real ship. Section 9.7 varies the uncertain coefficients instead.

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
* Gains from pole placement, then a grid search over {{PID_GRID_N}} configurations × {{PID_TUNE_EPS}} training-distribution episodes. The selected configuration reached {{PID_TUNE_SR}} success on its tuning seeds.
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

**Episodes.** {{N_EPS}} per scenario on test seeds {{TEST_SEEDS}}, never used for training, model selection or tuning. The same seed gives the same start state and gusts for both controllers, so the results are **paired**.

**Statistics**
* Wilson intervals for rates and t-intervals for means.
* Exact McNemar test per scenario for success, with raw and Holm-adjusted p-values.
* Pooled numbers reuse seeds across scenarios, so their 95 % intervals come from a cluster bootstrap over seed IDs (2000 resamples).
* Impact speed exists only for contacts, so episodes without contact are always reported alongside it.
* With {{N_EPS}} episodes, a success rate near 50 % is uncertain by about ±{{POWER_PP}} percentage points.
