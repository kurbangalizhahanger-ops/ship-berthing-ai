# Milestones 3 and 5: Disturbances, Berthing Environment and Reward

## 1. Environmental disturbances (`simulation/disturbances.py`)

### Direction conventions
These follow the conventions on real charts and in weather reports. Mixing them up is the most common sign error.

| Quantity | Convention | Example |
|---|---|---|
| Wind direction β_w | direction the wind comes **from**, clockwise from North | 270° = west wind, blows toward East |
| Current direction β_c | direction the water flows **toward**, clockwise from North | 030° = flows toward NNE |

### Wind (physically modelled, coefficient values assumed)
The ship feels the **apparent** wind: air velocity minus ship velocity, both over ground.
Let γ be the angle the apparent wind comes from, relative to the bow (0 = head wind, +90° = from starboard), and V its speed:

```
X = −½ ρ_air V² c_x cos γ  A_F          head wind pushes the ship astern
Y = −½ ρ_air V² c_y sin γ  A_L          wind from starboard pushes to port
N = −½ ρ_air V² c_n sin 2γ A_L L        a bow-quarter wind turns the bow away
```
The *form* (cos γ, sin γ and sin 2γ dependence) is the simplified wind-coefficient model described by Fossen (2021). The *values* c_x = 0.70, c_y = 0.85, c_n = 0.10 and the above-water areas A_F = 160 m², A_L = 600 m² are **assumptions** [ASSUM] chosen to be of the usual order of magnitude for a small cargo ship. They are not taken from a specific data set. Measured coefficients exist (for example the regression of Blendermann or Isherwood) and would be the next step.

**Gusts (simplified):** gust speed g follows a first-order random (Ornstein–Uhlenbeck) process with time constant 20 s and standard deviation 10 % of the mean wind. It is discretised exactly:
g ← a·g + σ√(1−a²)·N(0,1), with a = e^(−Δt/τ). The process is seeded, so episodes are reproducible.

### Current (physically modelled)
The current is uniform and constant. It enters through the **relative velocity** ν_r = ν − ν_c in every hydrodynamic force (Milestone 2). A unit test checks that a ship drifting with the current feels zero force.

### Waves (simplified approximation)
Waves are modelled as a zero-mean periodic force (amplitude A, period 8 s) projected by the relative wave angle. This is **not** a wave spectrum or a seakeeping model. It is used only in one "unseen" test scenario. Harbours are sheltered, so waves are off by default.

### Magnitudes (useful for interviews)
| Disturbance | Force on HV-100 | Compared with |
|---|---|---|
| 15 kn beam wind | ≈ 19 kN sideways | bow + stern thrusters: 85 kN at rest |
| 0.5 kn (0.26 m/s) beam current, ship at rest | ≈ 16 kN (cross-flow drag ½ρ T C_d L v²) | |
| 1.0 kn current toward 030°, onshore part 0.26 m/s | ≈ 16 kN | |

Current matters more than you might expect. Water is about 840 times denser than air, so even a gentle current pushes on the hull as hard as a strong wind.

## 2. Berthing geometry

* The fender line is the North–South line y = 0, with water at y < 0. The ship berths **starboard side to**, heading North.
* Target: ship centre at (0, −8 m), heading 0°.
* Start conditions (random per episode): 420–550 m South, 32–62 m off the berth line, heading −5° to +10°, speed 1.2–2.0 m/s.
  These ranges are **physically feasible**. Full astern decelerates the ship by at most about 0.0095 m/s², so stopping from 2 m/s needs at least 210 m. An earlier version started at 220 m and 2.5 m/s, which no controller could stop in time.
* Operating area: x ∈ [−700, 300] m, y ≥ −400 m.
* Contact is detected at the four hull corners every 0.25 s.

## 3. Safe berthing envelope (success definition)

Success is judged at the **first contact** of any hull corner with the fender line:

| Criterion | Limit | Why |
|---|---|---|
| Along-quay position error | ≤ 10 m | bollards and gangway need the ship at the planned spot |
| Heading error | ≤ 5° | parallel contact spreads the load over several fenders |
| Lateral impact speed, at the contact corner | ≤ 0.15 m/s | fender energy ½mv²; same order as design berthing speeds for small ships in favourable conditions (PIANC 2002). The exact value is assumed |
| Longitudinal speed at contact | ≤ 0.20 m/s | avoids fender shear and damage to the quay edge |
| Yaw rate | ≤ 0.2 °/s | a rotating ship brings the bow or stern in hard |

Contact that fails any criterion is a **collision** (`hard_contact`). It is never counted as a success. Contact outside the berth zone is also a collision.

Why 0.15 m/s matters: the fender must absorb kinetic energy E = ½ m_eff v².
With m_eff ≈ m + m_A,sway ≈ 13.7 × 10⁶ kg:
* 0.15 m/s → 154 kJ
* 0.30 m/s → 616 kJ, **four times** as much

## 4. Observation (24 values, normalised to roughly ±1)

| Index | Signal | Scale |
|---|---|---|
| 0–2 | along-quay error, cross-track error, nearest-corner gap | 100 m, 50 m, 20 m |
| 3–4 | sin, cos of heading error | – |
| 5–7 | u, v, r | 2 m/s, 0.5 m/s, 0.02 rad/s |
| 8–9 | velocity over ground (North, East) | 2, 0.5 m/s |
| 10–12 | wind speed (with gust), sin/cos of relative wind angle | 10 m/s |
| 13–14 | current in body axes | 0.5 m/s |
| 15–18 | actual rudder, thrust, bow thrust, stern thrust | their maxima |
| 19–22 | previous commanded action | – |
| 23 | fraction of episode time remaining | – |

Sin/cos is used instead of the raw angle so that 359° and 1° look similar to the network.
The PID controller receives the same information, unnormalised.

## 5. Action (4 values in [−1, 1], applied every 2 s)
rudder (±35°), propeller thrust (−72 … +120 kN), bow thruster (±50 kN), stern thruster (±35 kN).
The rate limits and saturation of the ship model apply to both controllers in exactly the same way.

## 6. Reward function

Per control step (Δt = 2 s):

```
r = [Φ(s') − Φ(s)]                                   potential-based shaping
    − 0.01 Δt                                         time
    − 0.1  max(0, U − (0.15 + 0.008 ρ)) Δt            overspeed vs distance ρ to target
    − 0.5  max(0, v_lat − (0.10 + 0.02 gap)) Δt       closing on the quay too fast
    − 0.002 (T² + F_b² + F_s²) Δt                     control effort (normalised)
    − 0.02 ‖a_t − a_{t−1}‖²                           actuator oscillation
Φ(s) = −3 ρ/100 m − 1 · e^(−ρ/50 m) · |e_ψ| / 10°
terminal:  success   +10 + 5·max(0, 1 − 0.5 v_lat/0.15 − 0.25 |e_x|/10 − 0.25 |e_ψ|/5°)
           collision −10 − 10·min(v_impact, 1 m/s)
           out of area −10,  timeout −10
```

**Why each term is there:**
* **Progress shaping**, in the potential-based form of Ng, Harada & Russell (1999), rewards progress toward the berth. The heading term only switches on near the berth (e^(−ρ/50 m)), because far away the ship must point *across* toward the quay.
  **Important caveat:** Ng et al. prove that shaping leaves the optimal policy unchanged only when the shaping uses the **same discount γ as the agent**: F = γΦ(s′) − Φ(s). We use Φ(s′) − Φ(s) (γ_s = 1) while PPO uses γ = 0.995. So this shaping is a **heuristic and not strictly policy-invariant**. Under PPO's discounting it leaves an extra term that acts like a small additional time cost. We accept that on purpose (reason below), and the success envelope, not the reward, defines what counts as a good berthing.
  I use the undiscounted difference Φ(s′) − Φ(s). With the discounted form γΦ(s′) − Φ(s) and a negative potential, every step spent far away earns a small bonus. Testing showed a "stop and wait" policy earning **+5 to +11**, which would teach PPO to wait. With the undiscounted form, the sum over an episode is simply Φ_end − Φ_start.
* **Overspeed profile:** v_safe = 0.95 m/s at 100 m and 0.31 m/s at 20 m. This follows standard practice of approaching slowly and is consistent with the success envelope.
* **Lateral speed profile:** v_lat,safe = 0.10 m/s + 0.02 s⁻¹ × gap, so the closing speed falls toward the fender line.
* **Effort and smoothness** are small, so they shape behaviour without dominating it. They discourage "bang-bang" actuator chattering, which wears real machinery.
* **Terminal terms:** success (+10 to +15) must beat every failure (−10 to −20). Timeout is penalised as much as a gentle collision, so that hovering safely near the quay is never the best strategy.

**Weights were not chosen at random.** They were set so that the outcomes rank in the intended order, and that ranking is verified by a unit test (`test_reward_prefers_berthing_over_waiting`). Measured returns:

| Policy | Return |
|---|---|
| PID berthing successfully | ≈ +21 |
| Stop and wait | ≈ −14 |
| Do nothing (drifts into the quay) | ≈ −17 |

Reward sensitivity is discussed in the report (Section 10).

## 7. Termination and truncation
* `terminated`: success, collision, leaving the operating area, or a numerical error.
* `truncated`: the 900 s time limit. Gymnasium separates the two, so PPO can bootstrap the value of a state that was cut off by time rather than ended.
