# Interview Preparation

Use this to rehearse. Say each answer **in your own words**; examiners notice memorised text.
Every answer here can be checked against the code and documents in this repository.

## Be honest about who did what
Admissions interviewers value honesty more than polish. A defensible split:
* **AI tools wrote:** most of the code, the first drafts of the documents, and the 3D viewer. They also ran the experiments and pointed out bugs.
* **You must be able to do yourself:**
  * derive η̇ = R(ψ)ν and explain every term of the 3-DOF equation;
  * explain why each assumption was made and what it costs;
  * read and explain every figure and table;
  * explain why each bug happened (the double-counted Munk moment, the reward that paid for waiting, the infeasible start states);
  * defend the fairness of the comparison and say what the results do **not** prove.
* Say it plainly: *"I used an AI assistant as a tutor and coding assistant. The project statement says so. What I bring is that I understand and can defend every decision."* Then prove it with the whiteboard questions at the end of this file.

## The 60-second project summary
> "I built a simplified but physically based simulator of a 100-metre ship manoeuvring in a harbour. It covers three degrees of freedom: surge, sway and yaw. It includes added mass, hydrodynamic damping, a rudder model, thrusters, and wind and current. I checked it against the IMO manoeuvring standards. Six of seven criteria were met; the crash stop was not, and I explain why. Then I compared two ways of berthing the ship automatically: a conventional cascade PID controller that I designed and tuned, and a reinforcement-learning agent trained with PPO. Both used the same simulator, the same start conditions and the same random seeds. I measured success rate, impact speed and accuracy over 15 scenarios with 50 episodes each. The honest result is in the report: [state the headline numbers from reports/engineering_report.md]."

## 1. Ship dynamics
**Q: Why three degrees of freedom and not six?**
Berthing happens in the horizontal plane, in sheltered water. Heave, roll and pitch barely change position and heading there, so 3-DOF captures what matters for the control problem at much lower complexity. Six degrees of freedom would matter for seakeeping in waves.

**Q: What is added mass, and why does it matter for berthing?**
When the hull accelerates, it must also accelerate the surrounding water. Sideways, that is about as much water as the ship's own mass: Y_v̇ ≈ −m in our model. So a ship drifting sideways at 0.3 m/s carries roughly twice the kinetic energy you would expect from its own mass, and the fenders must absorb all of it.

**Q: What are the Coriolis terms?**
Newton's law holds in a fixed frame. We write the equations in a frame that turns with the ship, which creates apparent forces such as m·u·r in sway. These terms do no work; they only move energy between directions.

**Q: What went wrong in your model, and how did you find it?**
The first version over-shot a 10/10 zig-zag test by 104°. Clarke's derivatives come from model tests that measure the *total* hull force, so they already include the Munk moment. I had added it again through the added-mass Coriolis matrix. I switched to the MMG structure, which avoids that double counting, and the overshoot dropped to about 6°. The exact numbers are in `data/results/milestone2/manoeuvre_summary.json`, and a regression test reproduces the bug. Lesson: validation tests exist to catch exactly this kind of error.

**Q: Why RK4 with a fixed time step?**
Fixed steps make runs reproducible and match a digital controller. A unit test confirms 4th-order convergence: halving the step reduces the error about 16 times. In a 300 s turn at Δt = 0.5 s, Euler's position error was 2.7 m and RK4's was under 1 mm.

**Q: Is your simulator accurate?**
It is *plausible*, not validated against a real ship. The vessel is hypothetical, and many parameters are assumptions, which I label in the code. The most important missing effect for berthing is **shallow water and quay interaction**, which can increase sway damping several times.

## 2. Disturbances
**Q: How do wind and current differ physically?**
Wind acts on the above-water area through air (ρ ≈ 1.2 kg/m³). Current acts on the underwater hull through water (ρ ≈ 1025 kg/m³), and it changes the ship's velocity *relative to the water*. That is why a 0.5 kn cross-current pushes about as hard as a 15 kn wind on this ship.

**Q: What conventions did you use for direction?**
Wind direction is where it comes *from*; current direction is where it flows *toward*. These are the meteorological and oceanographic conventions, and unit tests check both.

## 3. Control
**Q: Explain your PID controller.**
It has three layers:
* Guidance makes set-points: a path, line-of-sight steering, a braking speed profile and a final lateral approach.
* PID loops turn errors into desired forces for surge, sway and yaw.
* Thrust allocation shares those forces between rudder, bow thruster and stern thruster according to what each can deliver at the current speed.

**Q: What is integral windup?**
While the actuator is saturated, the integral term keeps growing. When the error reverses, it takes a long time to unwind, which causes overshoot. I stop integrating when integrating would push further into saturation.

**Q: Why did you add a stern thruster?**
With only a bow thruster, any sideways push also rotates the ship, and the rudder produces no force at zero speed. My first PID could not move the ship sideways at the berth. Real single-screw ships use tugs for that, and I don't model tugs, so I gave both controllers a stern thruster, which many modern feeders have. It is documented as an assumption.

**Q: Is the comparison fair?**
Mostly, and I can name the exceptions.
* **The same for both:** simulator, start states, seeds, control rate and actuator limits. The PID was tuned only on training conditions, and the test seeds were never used for training, model selection or tuning.
* **Asymmetries:**
  * the PID uses model knowledge (with the nominal model, so it is also "wrong" in the plant-mismatch test);
  * PPO sees wind and current directly;
  * the PID's tuning searched 5 parameters, while PPO's hyper-parameters were not tuned;
  * the main PPO result comes from one training run.

## 4. Reinforcement learning
**Q: Explain PPO simply.**
The agent tries actions and gets rewards. A value network learns how good each state usually is. The advantage says whether an action was better or worse than expected. PPO changes the policy to make good actions more likely, but it *clips* the change: the probability ratio may move only ±20 % per update, so learning can't destroy itself with one big step.

**Q: How did you design the reward?**
* Progress shaping in potential-based form. Ng et al. prove policy invariance only with the same discount as the agent; I use the undiscounted difference (because the discounted version rewarded waiting), so mine is a heuristic and I say so.
* Penalties for going too fast for the remaining distance and for closing on the quay too fast.
* Small penalties for effort and for actuator oscillation.
* A large bonus for success, and penalties for collision, leaving the area and timeout.

I checked that a successful PID run scores clearly higher than "stop and wait" or "do nothing". That check caught a real bug: discounted shaping rewarded waiting.

**Q: How do you know PPO isn't overfitted?**
I kept training, validation and test seeds separate. I also tested in four scenarios outside the training range: stronger wind, stronger current, combined, and waves.

**Q: Why might PPO be worse than PID, or better?**
* *PPO might be better:* it can use all actuators together in ways a fixed design doesn't, and it sees wind and current directly.
* *PID might be better:* its behaviour is designed, explainable and verifiable, it uses model knowledge, and it needs no training.
* For real ships, certification and predictability matter a lot. That favours classical or model-based control, possibly with learning as an assistant.

## 5. Results and statistics
**Q: Are your differences significant?**
* I used paired tests on the same seeds: McNemar for success and Wilcoxon for impact speed.
* I report the p-values both raw and Holm-corrected, because 19 tests at 5 % would give about one false positive by chance.
* Pooled numbers reuse the same seeds in every scenario, so I used a cluster bootstrap over seeds, not a naive interval.
* With 50 episodes, a success rate near 50 % is only known to about ±14 percentage points.

**Q: Why is impact speed a tricky metric?**
It only exists when the ship touches the quay. A controller that times out never gets an impact speed, so averaging only over contacts can flatter it. That's why success rate is my primary outcome, and I always report how many episodes had no contact.

**Q: What would you do next?**
* Add shallow-water and bank effects.
* Add sensor noise and actuator delay.
* Model tugs and mooring lines.
* Train with several seeds to measure training variance.
* Validate the hydrodynamic model against published free-running model tests, for example the KVLCC2 benchmark data of the SIMMAN workshops.

## Practice: explain these on a whiteboard
1. Draw the NED and body frames, and show why ẋ = u·cos ψ − v·sin ψ.
2. Sketch the turning circle and mark advance and tactical diameter.
3. Draw the three-layer cascade controller.
4. Draw the RL loop: agent, environment, observation, action, reward.
5. Explain why fender energy grows with v².
