### 10.1 Answer to the research question
**With the pre-specified default reward, no. With a precision reward, PPO matched the PID on in-distribution success and came within about 4 percentage points of it outside the training range, but the PID still stopped more accurately and, in most conditions, touched more gently.** With the default reward, the tuned PID succeeded at least as often as PPO in every in-distribution scenario, and touched the quay more gently. In calm water, for example:

| Calm water (S1) | PPO | PID |
|---|---|---|
| Lateral contact speed | {{SUMM|S1|PPO|lateral_impact_speed_mean|f3}} m/s | {{SUMM|S1|PID|lateral_impact_speed_mean|f3}} m/s |
| Position error of successful berthings | {{SUMM|S1|PPO|position_error_success_mean|f1}} m | {{SUMM|S1|PID|position_error_success_mean|f1}} m |
| Time to berth | {{SUMM|S1|PPO|time_to_berth_mean|f0}} s | {{SUMM|S1|PID|time_to_berth_mean|f0}} s |

With the pre-specified default reward, PPO's only consistent advantage was **speed**.

**What depends on the training run, and what does not.** Repeating PPO training with {{SEEDVAR|n_runs|int}} seeds changed its in-distribution success considerably, from {{SEEDVAR|success_min|pct}} to {{SEEDVAR|success_max|pct}}; the best seed came close to the PID. The *quality* of PPO's berthings was consistent across seeds:
* median contact speed {{SEEDVAR|impact_min|f3}}–{{SEEDVAR|impact_max|f3}} m/s, against {{HEAD|in_distribution|PID|impact_speed_median_iqr|f3}} m/s for the PID;
* position error {{SEEDVAR|poserr_min|f1}}–{{SEEDVAR|poserr_max|f1}} m, against {{HEAD|in_distribution|PID|position_error_successful|f2}} m.

So the success-rate gap is partly a matter of training luck, while the PID's advantage in softness and precision is robust.

**The answer depends strongly on the reward, though (Section 9.6).** Retrained with a reward that pays for precise, slow contact, PPO reached:
* {{ABL|abl|test_success_rate|pct}} in-distribution success, with {{ABL|abl|test_collision_rate|pct}} collisions;
* a median contact speed of {{ABL|abl|test_median_impact_speed|f3}} m/s, against {{HEAD|in_distribution|PID|impact_speed_median_iqr|f3}} m/s for the PID;
* a position error of {{ABL|abl|test_mean_position_error_success|f1}} m, against {{HEAD|in_distribution|PID|position_error_successful|f2}} m.

It matched the PID on success, but the PID stayed softer and more precise. That reward was designed after inspecting test-set failures, so Section 9.8 repeats the comparison on fresh seeds. Those are the confirmatory numbers.

**A caveat on the PID's near-perfect score.** It depends on assumed coefficients. Section 9.7 shows that changing one assumed thruster coefficient can move the success rate in a single scenario by tens of percentage points. Both controllers' results hold only for this hypothetical vessel.

### 10.2 Why the PID was softer and more accurate (hypothesis tested in 9.6: {{ABL_VERDICT}})
**The PID's design** stops the ship abreast of the berth and closes the last metres at a few cm/s, with integral action removing steady drift.

**PPO was only given the success envelope.**
* Any contact below 0.15 m/s within ±10 m counts as success.
* The quality bonus falls by only about 0.1 reward units per metre of position error, small next to the +10 success bonus.
* The time penalty and progress shaping reward finishing early.

**Hypothesis:** PPO learned to touch sooner, faster and less precisely because that is what the reward paid for. Section 9.6 tests this by retraining with a reward that pays for precision. Of PPO's {{FM|matrix|PPO|hard_contact}} matrix-scenario collisions:
* {{FM|matrix|PPO|violated_position}} broke the **position** tolerance;
* {{FM|matrix|PPO|violated_longitudinal_speed}} broke the **longitudinal-speed** limit, meaning the ship was still moving along the quay;
* {{FM|matrix|PPO|violated_lateral_speed}} broke the lateral-speed limit.

(A collision can break several criteria at once.) The position tolerance is involved in nearly all of PPO's collisions.

**What the head-wind and combined scenarios show.** The largest in-distribution gaps were:
* D1, head wind 15 kn: PPO {{SUMM|D1|PPO|success_rate|pct}}, PID {{SUMM|D1|PID|success_rate|pct}};
* S8, 15 kn + 1.0 kn: PPO {{SUMM|S8|PPO|success_rate|pct}}, PID {{SUMM|S8|PID|success_rate|pct}}.

The episode data show two different failure patterns (negative = short of the target).
* **A systematic bias pushed over the tolerance (D1, S4).** Even PPO's *successful* calm-water berthings had a mean signed position error of {{CONTACT|S1|PPO|success|position_error|s1}} m. In D1, its {{CONTACT|D1|PPO|hard_contact|position_error|n}} collisions had a mean signed error of {{CONTACT|D1|PPO|hard_contact|position_error|s1}} m, at a gentle lateral speed of {{CONTACT|D1|PPO|hard_contact|lateral_impact_speed|f3}} m/s. In S4 the mean was {{CONTACT|S4|PPO|hard_contact|position_error|s1}} m. These were soft berthings in the wrong place: the bias, plus a little extra drift from the wind, crossed the 10 m limit.
* **Overshoot with a following current plus strong wind (S8).** The current toward 030° has a component *along* the quay, in the ship's direction of travel. Most of PPO's {{CONTACT|S8|PPO|hard_contact|position_error|n}} collisions in S8 happened *past* the target, with a median signed error of {{CONTACT|S8|PPO|hard_contact|position_error|m1}} m: the ship was carried beyond the berth before it stopped. The same current without wind (S6) was handled well ({{SUMM|S6|PPO|success_rate|pct}} success), so it is the *combination* of current and 15 kn onshore wind that PPO had not learned to manage. Fig. 13 shows the mechanism directly: PPO approaches noticeably faster than the PID and is still moving at several tenths of a metre per second when it reaches the target position, while the PID is almost stopped. PPO brakes too late for these conditions. The same overshoot appears under plant mismatch (R3, a 20 % heavier ship with more momentum), with a median of {{CONTACT|R3|PPO|hard_contact|position_error|m1}} m.

The PID first stops abreast of the berth and then moves sideways, so it is insensitive to both patterns. These are observations about *how* PPO failed. *Why* its policy behaves that way is the hypothesis above.

**The ablation (9.6) {{ABL_VERB}} the hypothesis, under its pre-registered rule.** If supported, the main engineering lesson is: a learning controller optimises the reward, not the intent. If accuracy and softness matter more than speed, the reward must say so, for example with a bonus that falls steeply with error and contact speed, or by requiring a "settled" ship before contact counts.

### 10.3 Where PPO did better
**R2, the pure onshore cross-current (toward 090°, outside the training directions).** PPO succeeded in {{SUMM|R2|PPO|success_rate|pct}} of episodes against {{SUMM|R2|PID|success_rate|pct}} (McNemar p = {{TEST|R2|mcnemar_p|sci}}).
* The PID's guidance assumes drift mainly along its path. Its crab compensation and lateral profile cannot hold the ship off against a steady set straight onto the quay.
* A plausible but untested explanation is that PPO, coordinating all four actuators without a fixed path, held the ship off better.

**A fixed design can fail abruptly outside the conditions it was designed for; a learned policy can degrade more gracefully.**

### 10.4 Robustness and generalisation
**Strong onshore wind.** At 15 kn (S4), near the 17 kn training edge, PPO reached {{SUMM|S4|PPO|success_rate|pct}} and the PID {{SUMM|S4|PID|success_rate|pct}}. The difference is not significant after Holm correction. At 22 kn (U1): PPO {{SUMM|U1|PPO|success_rate|pct}}, PID {{SUMM|U1|PID|success_rate|pct}}. The PID's integral action compensates any steady force short of saturation. A plausible but untested reason for PPO's drop is that training sampled wind speed and direction uniformly, so strong winds from one particular direction were rare.

**Plant mismatch (R3).** PID {{SUMM|R3|PID|success_rate|pct}}, PPO {{SUMM|R3|PPO|success_rate|pct}}. The data show that PPO's R3 failures were overshoots (10.2, Fig. 13). A plausible but untested explanation is that its policy implicitly learned the stopping behaviour of the nominal ship, while the PID closes a feedback loop on the measured along-quay speed and position, so a heavier ship simply makes it brake a little later.

**Noise and a 2 s delay (R4).** Both stayed high: PPO {{SUMM|R4|PPO|success_rate|pct}}, PID {{SUMM|R4|PID|success_rate|pct}}.

**Beyond the ship's capability.** Both failed every episode of U3 (20 kn + 1.3 kn). With the model's own formulas, the steady onshore force at rest is about {{U3_FORCE_KN}} kN ({{U3_WIND_KN}} kN wind + {{U3_CURRENT_KN}} kN current). That is {{U3_SHARE}} % of the {{THRUST_CAP_KN}} kN combined thruster capacity at rest, and the thrusters lose effectiveness as soon as the ship moves. Little capacity is therefore left to stop a ship that is already drifting sideways. Without tugs this is probably impossible for any controller, so U3 (and R1, below) are floor cases: they say little about the *difference* between the controllers. R1, the close fast start, defeated both (PPO {{SUMM|R1|PPO|success_rate|pct}}, PID {{SUMM|R1|PID|success_rate|pct}}). **Neither design can abort an approach safely; a real system would need that.**

### 10.5 Practicality
* **PPO** needed about {{TRAIN_H}} h of CPU training per run plus model selection. Its validation success rose, fell and recovered before peaking late (Fig. 11), so the tested model partly reflects that selection step. Seed variance is in Section 9.1.
* **The PID** needed minutes of grid search. Every action it takes can be traced to a gain, a set-point or an allocation rule, and stability and saturation can be analysed with standard tools. Verifying a neural policy is still a research problem.

### 10.6 What this means in a real port
Contact speed and fender energy size the fender system and limit damage to the quay (PIANC, 2002). Here, the conventional controller kept them well inside the envelope, while the learning controller berthed faster but harder and less precisely.

The results argue for **classical, verifiable control as the backbone, with learning used where fixed designs break down**, such as unusual set directions or actuator faults. Two possible forms:
* a PID or model-predictive controller with a learned correction;
* a learned policy whose reward encodes the PID's virtues.

All of this holds only for this hypothetical ship, deep-water hydrodynamics, perfect sensing in most scenarios and one main training run (Section 11).
