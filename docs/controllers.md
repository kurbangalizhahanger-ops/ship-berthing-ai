# Milestones 6 and 7: PID Baseline and PPO

## Part A: Conventional baseline (`controllers/pid_controller.py`)

### A1. PID in one paragraph
A PID controller turns an error e(t) (set-point minus measurement) into a command:

u = Kp·e + Ki·∫e dt + Kd·de/dt

* **P (proportional)** reacts to the present error. More Kp gives a faster response but more overshoot.
* **I (integral)** reacts to accumulated past error. It removes steady offsets, for example a constant wind pushing the ship off course.
* **D (derivative)** reacts to how fast the error is changing, which damps oscillation.
  We use the **measured** yaw rate (−r) instead of differentiating the error. This avoids a "derivative kick" when the set-point jumps.
* **Saturation:** every actuator has limits, so the output is clipped.
* **Integral windup:** while the output is saturated, the integral keeps growing. When the error finally reverses, the controller overshoots badly.
  We use **conditional integration**: stop integrating when integrating would push further into saturation. This is unit-tested in `test_pid_anti_windup`.

### A2. Why a single PID is not enough: the cascade architecture
A ship is **under-actuated** at speed. You cannot push it sideways directly; you change heading and let forward motion carry it across. At low speed, the rudder loses its force (no water flowing past it). Three layers are used, as in autopilots and dynamic-positioning systems:

1. **Guidance** produces the set-points:
   * a straight approach path at angle θ, ending at a stand-off distance before the berth;
   * **line-of-sight (LOS) steering**: desired course χ_d = θ − atan(e_ct / Δ), where e_ct is the cross-track error and Δ the look-ahead distance;
   * **crab-angle compensation**: wind and current make the ship move at an angle β to its heading. The heading set-point is ψ_d = χ_d − β̂, where β̂ is a low-pass filtered estimate of β. The path also keeps extra clearance (L/2)·sin|β̂|, because a crabbing ship's bow or stern swings toward the quay;
   * a **braking profile**: ẋ_d = min(√(2·a_brake·e_x), k·e_x, u_max), the speed from which the ship can still stop at the berth with deceleration a_brake;
   * in the final zone: heading 0 and a lateral closing speed that falls as the gap closes.
2. **PID loops** turn the set-points into desired forces: speed loop → X_d, heading loop → N_d, lateral loop → Y_d.
3. **Thrust allocation** decides which actuator delivers each force. Thrust = X_d. The sway force and yaw moment are shared between rudder, bow thruster and stern thruster by **weighted least squares**:
   minimise Σ z_i²/w_i subject to A·z = [Y_d, N_d], with each weight w_i equal to that actuator's *current* capacity squared.
   The rudder's capacity grows with its inflow speed; the thrusters' capacity falls with ship speed.

### A3. Tuning procedure
1. **Pole placement** for initial gains. Each loop is treated as a mass m_ii (rigid body plus added mass) driven by a force, and the gains are chosen for a target bandwidth ω and damping ratio ζ = 0.9:
   * speed and lateral PI: Kp = 2ζω·m_ii, Ki = ω²·m_ii
   * heading PID: Kp = ω²·m_33, Kd = 2ζω·m_33, Ki = ω³·m_33/10
2. **Debugging on training conditions.** Four real problems were found and fixed:
   * heading control instead of course control under cross-current;
   * the stand-off ignored bow swing;
   * a single bow thruster cannot produce pure sideways motion;
   * crab angle grew too large at low speed.
3. **Grid search** (`scripts/tune_pid.py`) over 72 combinations of heading and lateral bandwidth, approach angle and lateral profile, with 40 training-distribution episodes each (seeds 600000–600039, never the test seeds). Ranking: highest success rate, then lowest impact speed. The selected configuration is in `controllers/pid_tuned.json`, and every row is in `data/results/pid_tuning.csv`.

### A4. Fairness
| Aspect | PID | PPO |
|---|---|---|
| Ship model, disturbances, start states | identical (same seeds) | identical |
| Control interval | 2 s | 2 s |
| Actuators and limits | same 4 | same 4 |
| State information | same (unnormalised) | same (normalised) |
| Model knowledge | **yes**: inertia, rudder and thruster formulas | **no**: learned by trial and error |
| Disturbance feed-forward | no (integral action) | sees wind/current in observation |
| Tuning budget | 72 configs × 40 episodes ≈ 1.3 M steps | 5 M training steps |

The PID was not deliberately weakened. It was debugged on training conditions and then grid-tuned; the tuning score of every configuration is stored in `data/results/pid_tuning.csv`, and the selected one in `controllers/pid_tuned.json`. The PID plans with the *nominal* ship model, so in the plant-mismatch test (R3) it does not know the true parameters, just as PPO does not.

Two asymmetries remain, and are stated in the report:
* PPO observes wind and current directly. The PID has no feed-forward and relies on integral action.
* Only 5 of the PID's parameters were tuned. PPO's hyper-parameters were not tuned at all.

## Part B: PPO from first principles

### B1. The reinforcement-learning loop
* **Agent:** the neural-network policy.
* **Environment:** the ship simulator.
* At each step, the agent sees an **observation**, chooses an **action** (actuator commands) and receives a **reward**.
* The goal is to maximise the expected **return**, G = Σ γᵗ r_t.

### B2. Policy and value function
* **Policy π_θ(a|s):** a neural network (2 layers × 256 tanh units) that outputs the mean of a Gaussian over the 4 actions. A learned standard deviation provides exploration.
  * Training: actions are *sampled* from the Gaussian, which is exploration.
  * Evaluation: the *mean* action is used, which is exploitation and is deterministic.
* **Value function V_φ(s):** a second network that predicts the expected return from state s. It is used only during training, to judge whether an action turned out better or worse than expected.

### B3. Advantage estimation (GAE)
The advantage A_t says how much better action a_t was than average:

* TD error: δ_t = r_t + γ·V(s_{t+1}) − V(s_t)
* GAE: Â_t = Σ_k (γλ)^k · δ_{t+k}

λ trades bias (λ → 0 relies on the value network) against variance (λ → 1 relies on noisy actual returns). We use λ = 0.95.

### B4. The clipped objective, the key idea of PPO
Let ρ_t = π_θnew(a_t|s_t) / π_θold(a_t|s_t) be the probability ratio. PPO maximises

L = E[ min( ρ_t·Â_t, clip(ρ_t, 1−ε, 1+ε)·Â_t ) ], with ε = 0.2.

Without the clip, one large gradient step could change the policy drastically and wreck what it had learned. With the clip, once the new policy is more than 20 % more (or less) likely to repeat an action, there is no further gain from pushing it. Each update stays inside a "trust region". (Schulman et al., 2017.)

### B5. Hyper-parameters (`training/train_ppo.py`)
| Parameter | Value | Meaning and reason |
|---|---|---|
| learning_rate | 3e-4 → 0 (linear) | Adam step size; decaying it stabilises the end of training |
| n_steps × n_envs | 1024 × 8 = 8192 | experience per update; episodes last up to 450 steps, so this covers roughly 20–40 episodes |
| batch_size | 256 | minibatch size for each gradient step |
| n_epochs | 10 | passes over each batch of experience |
| gamma γ | 0.995 | effective horizon 1/(1−γ) = 200 steps = 400 s, the length of the final approach |
| gae_lambda λ | 0.95 | advantage bias/variance trade-off |
| clip_range ε | 0.2 | trust-region size |
| ent_coef | 0 | exploration comes from the Gaussian noise (initial std e^(−0.5) ≈ 0.6) |
| network | [256, 256] tanh, separate policy and value nets | small MLP; a GPU is unnecessary |

### B6. Exploration versus exploitation
* Early in training, the wide Gaussian makes the agent try many actuator combinations, and it mostly collides or drifts away.
* As the learned standard deviation shrinks, the agent exploits what works.
* If it shrinks too early, the agent can lock into a mediocre strategy. That is why we validate on 30 fixed seeds every 250 k steps and keep the best model.
