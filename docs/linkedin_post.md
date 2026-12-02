# LinkedIn post (draft; rewrite it in your own voice before posting)

Can an AI berth a ship more gently than a classical autopilot? I built a simulator to find out.

As a prospective Port, Waterway and Coastal Engineering student, I wanted to understand the last few hundred metres of a ship's voyage: berthing. A ship touching a quay at 0.3 m/s puts four times as much energy into the fenders as one touching at 0.15 m/s, so "gentle" really matters.

What I built:
🔹 A 3-degree-of-freedom manoeuvring model of a hypothetical 100 m ship, based on published hydrodynamics (Fossen, Clarke, MMG). It meets 6 of 7 IMO manoeuvring criteria, and I report the one it fails.
🔹 Wind, gust and current disturbances.
🔹 A classical controller (line-of-sight guidance, PID loops, thrust allocation), tuned by grid search.
🔹 A reinforcement-learning agent (PPO, selected after 4.50 M training steps).
🔹 A paired test: 19 scenarios × 50 episodes on test seeds neither controller saw in training. 8 of the scenarios lie outside the training conditions, including sensor noise and a model mismatch.

What I measured:
• Berthing success in in-distribution conditions: PPO 88 % vs PID 99 % (the same AI trained with other random seeds: 85 %–98 %)
• Harsher conditions never seen in training: PPO 46 % vs PID 68 %
• Robustness tests (noise, delay, model error, new start, new current direction): PPO 40 % vs PID 57 %
• Mean impact speed when touching the quay: PPO 0.131 m/s vs PID 0.043 m/s

The AI did not simply win, and finding out why taught me the most.
The AI did better in one case: a cross-current from a direction it had never trained on (50 % vs 14 % success), where the hand-designed strategy broke down. The classical controller berthed far more softly and precisely, while the AI berthed faster. The AI learned exactly what my reward paid for: it counted any contact inside the safety limits as a success, so the AI had no reason to be gentler or more precise than that.

My biggest lessons:
1. Validation catches real bugs. My first model over-shot a zig-zag test by 104° because I had counted one hydrodynamic force twice. The bug is now a regression test.
2. Rewards teach exactly what they pay for. My first reward paid the agent for waiting. When I changed the reward to pay for precise, gentle contact, the AI's success rose to 100 % (one training run, same test seeds) and its contact speed fell by 52 %, though the classical controller was still gentler. Because I designed that reward after seeing the failures, I re-tested it on brand-new seeds: 100 % success vs 99 % for the classical controller.
3. A fair baseline takes as much work as the AI.

This is a simplified educational prototype. It has no shallow-water effects and is not a navigation system. Code, report and a 3D replay:
💻 https://github.com/kurbangalizhahanger-ops/ship-berthing-ai
🌊 https://kurbangalizhahanger-ops.github.io/ship-berthing-ai/

Built with help from AI tools for code and explanations.

#PortEngineering #CoastalEngineering #NavalArchitecture #ReinforcementLearning #ControlSystems #AutonomousShipping
