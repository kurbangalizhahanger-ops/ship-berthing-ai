# 3-DOF Ship Model: Conventions, Assumptions and Derivation

This document records the physics behind `simulation/ship_model.py`. It is
the source material for the engineering report (Milestone 12).

Status labels: **[PUB]** published formula or value, **[ASSUM]** assumption
for an illustrative model, **[NUM]** chosen for numerical robustness.

---

## 1. Coordinate systems and sign conventions

**Earth-fixed frame {n} (NED, flat-Earth):** origin at a fixed point in the
harbour. `x` points North, `y` points East, `z` points down. Valid because a
harbour is a few km across, so the Earth's curvature and rotation do not matter.

**Body-fixed frame {b}:** origin at midship on the centre line (taken as the
centre of gravity, `x_g = 0` **[ASSUM]**). `x_b` points forward, `y_b` to starboard,
`z_b` down.

| Symbol | Meaning | Unit | Positive when… |
|---|---|---|---|
| x, y | position (North, East) | m | ship is North / East of origin |
| ψ | heading | rad | bow turned clockwise from North (ψ = 90° → bow East) |
| u | surge velocity | m/s | moving ahead |
| v | sway velocity | m/s | moving to starboard |
| r | yaw rate | rad/s | turning clockwise (to starboard) seen from above |
| δ | rudder angle | rad | trailing edge to starboard → ship turns to starboard |
| T | propeller thrust | N | pushing ahead |
| F_bt, F_st | bow / stern thruster force | N | pushing that end to starboard |

Angles are wrapped to (−π, π]. Wind direction = where it comes FROM, current direction = where it flows TOWARD (see docs/environment_and_reward.md).

## 2. Kinematics: η̇ = R(ψ) ν

A velocity measured on the ship (u ahead, v to starboard) must be rotated
by the heading to give North/East velocities:

```
ẋ = u cos ψ − v sin ψ
ẏ = u sin ψ + v cos ψ
ψ̇ = r
```

so R(ψ) = [[cos ψ, −sin ψ, 0], [sin ψ, cos ψ, 0], [0, 0, 1]]. It is
orthogonal (Rᵀ = R⁻¹), so going back from earth to body uses Rᵀ.
Check: ψ = 90° and u = 1 gives ẏ = 1 (bow East, ship moves East). ✔

## 3. Kinetics: Newton's 2nd law in a rotating frame

Newton's law, F = m a, holds in the earth frame. Writing it with body-frame
velocities requires differentiating vectors in a rotating frame, which
produces the **Coriolis/centripetal** terms. For a rigid body with `x_g = 0`:

```
m (u̇ − v r) = X
m (v̇ + u r) = Y
I_z ṙ       = N
```

In matrix form M_RB ν̇ + C_RB(ν) ν = τ with M_RB = diag(m, m, I_z) and
C_RB(ν)ν = [−m v r, m u r, 0]ᵀ. C_RB is skew-symmetric, so νᵀC_RBν = 0:
these terms redistribute energy between directions but never create it.

## 4. Hydrodynamic forces

### 4.1 Added mass (M_A)
Accelerating a ship also accelerates surrounding water, so the ship *feels*
heavier. Potential-flow theory makes this an extra inertia matrix:

```
M_A = −[[X_u̇, 0, 0], [0, Y_v̇, Y_ṙ], [0, N_v̇, N_ṙ]]
```
- X_u̇ = −2.7 ρ ∇^(5/3) / L² (Söding 1982, quoted in Fossen 2021) **[PUB]** → about 10 % of m
- Y_v̇, Y_ṙ, N_v̇, N_ṙ from Clarke et al. (1983) regression formulas **[PUB]** → Y_v̇ ≈ −m
- Y_ṙ and N_v̇ are replaced by their mean so M_A is symmetric, as ideal-fluid theory requires **[NUM]**

### 4.2 Added-mass Coriolis terms (MMG form)
Fossen's full ideal-fluid C_A(ν_r) includes a yaw moment (X_u̇ − Y_v̇) u v,
the **Munk moment**, which tries to turn a moving hull broadside. Clarke's
derivatives N_v′, Y_r′ come from captive model tests that measure the
*total* force on the hull, so the Munk moment is already in them. Using both
counts it twice. (Our first version did, and the ship overshot a 10/10
zig-zag by more than 100°. That is how the error was found.) Following the MMG
standard method (Yasukawa & Yoshimura 2015) **[PUB]**, we keep only
```
surge: +m_y v r  (on the force side),   sway: −m_x u r,   yaw: 0
```
with m_x = −X_u̇, m_y = −Y_v̇.

### 4.3 Damping d(ν_r)
Three physically different mechanisms:

1. **Surge resistance** (friction): X = −½ ρ S (1+k) C_F(Re) u|u|,
   C_F = 0.075/(log₁₀Re − 2)² (ITTC-1957) **[PUB]**, S = 1.7 L T + ∇/T
   (Denny–Mumford) **[PUB]**, 1+k = 1.2 **[ASSUM]**. Wave-making resistance is
   neglected: at berthing speeds the Froude number Fn = U/√(gL) < 0.1.
2. **Lift damping (hull as a low-aspect-ratio wing)**:
   Y = ½ρ|u|(Y_v′ L² v + Y_r′ L³ r), N = ½ρ|u|(N_v′ L³ v + N_r′ L⁴ r), Clarke (1983) **[PUB]**.
   These scale with forward speed |u| and vanish when the ship is not moving ahead or astern.
3. **Cross-flow drag (bluff body moving sideways)**: strip theory. A slice dx
   at position x moves sideways at v + x r and feels
   dY = −½ ρ T C_d |v + x r|(v + x r) dx, dN = x dY, with C_d = 0.8 **[ASSUM]**
   (Hoerner-type data, deep water). Integrated numerically with 40 strips.
   Closed forms used in tests: Y = −½ρTC_dL·v|v| (r = 0) and
   N = −(ρTC_dL⁴/64)·r|r| (v = 0), from ∫|x|³dx over [−L/2, L/2] = L⁴/32.

Plus a tiny linear sway/yaw damping (1×10⁻⁴ s⁻¹ × inertia) **[NUM]** so that
very small velocities still decay exponentially.

## 5. Actuators

**Propeller:** thrust T is commanded directly, limited to [−72, +120] kN and
8 kN/s **[ASSUM]**. Thrust does not depend on ship speed (a simplification).

**Rudder** (MMG structure **[PUB]**, interaction values **[ASSUM]**):
```
V_a   = (1 − w) max(u_r, 0)                 inflow behind the hull (wake)
V_inf = sqrt(V_a² + 2T⁺/(ρ A_p))            actuator-disc slipstream
u_R   = V_a + κ (V_inf − V_a)               part of slipstream reaching rudder
α_R   = δ + γ_R atan2(v + x_R r, u_R)       effective angle of attack
F_N   = ½ ρ A_R f_α (u_R² + v_R²) sin α_R   f_α = 6.13Λ/(Λ+2.25)  (Fujii)
X_R = −(1−t_R) F_N sin δ,  Y_R = −(1+a_H) F_N cos δ,  N_R = −(x_R + a_H x_H) F_N cos δ
```
The slipstream term is why a "kick ahead" (short burst of thrust with hard
rudder) can turn a nearly stopped ship, a standard berthing technique.

**Bow thruster:** lateral force F_bt at x = +0.42 L, ±50 kN, 10 kN/s **[ASSUM]**.
**Stern thruster** (added in Milestone 6): ±35 kN at x = −0.42 L, 7 kN/s **[ASSUM]**.
A single-screw ship with only a bow thruster cannot move sideways without tugs, and tugs
are not modelled, so a stern thruster (common on modern feeders and ferries) stands in for
that capability. Both controllers have it.

**Thruster loss with speed:** tunnel thrusters lose effectiveness as forward speed rises
(the jet is bent aft by the passing flow). Modelled as η = 1/(1 + (u/1.5 m/s)²)
**[ASSUM shape; the trend itself is well documented]**: η = 50 % at 1.5 m/s and < 10 % at 5 m/s.

Each actuator is saturated, then rate-limited, then held constant over the time step.

## 6. Current

For a uniform, constant current V_c (North, East), the body-frame current is
ν_c = Rᵀ(ψ)[V_cN, V_cE, 0]ᵀ and the relative velocity ν_r = ν − ν_c.
Because the body frame rotates, ν_c changes even though the current does not:
ν̇_c = [r v_c, −r u_c, 0]ᵀ. The full equation solved is

```
M ν̇ = τ + τ_ext − C_RB(ν)ν − c_A(ν_r) − d(ν_r) + M_A ν̇_c ,   M = M_RB + M_A
```

Check (unit-tested): a ship in a uniform current behaves exactly like a ship
in still water, shifted by V_c·t (Galilean invariance).

## 7. Numerical integration

State x = [x, y, ψ, u, v, r]. Fixed step, classical RK4: dt = 0.1 s in the
manoeuvring trials and 0.25 s in the berthing environment (checked: at dt = 0.5 s
RK4's position error after a 300 s turn is < 1 mm).
Why fixed: reproducible, and matches a digital controller that updates at
a fixed rate. Why ≤ 0.25 s: the fastest dynamics (yaw, rudder) have time
constants of ~10 s or more, so this gives ≥ 40 steps per time constant.
Unit test: halving dt reduces Euler's error ~2× (1st order) and RK4's ~16×
(4th order). Invalid states (NaN, speed > 15 m/s, |r| > 0.5 rad/s) stop the
simulation with `SimulationError`. Velocities are **never clipped**, because
clipping would break conservation of momentum and hide bugs.

## 8. Plausibility check against IMO MSC.137(76)

Run `python scripts/run_manoeuvres.py`. Results (simulated, hypothetical ship,
approach speed 7.50 m/s = 14.6 kn):

| Trial | Simulated | IMO limit | Within? |
|---|---|---|---|
| Advance (35°) | 4.22 L | 4.5 L | yes |
| Tactical diameter (35°) | 4.50 L | 5.0 L | yes |
| Initial turning (10°) | 2.21 L | 2.5 L | yes |
| 10/10 zig-zag 1st overshoot | 6.5° | 11.7° | yes |
| 10/10 zig-zag 2nd overshoot | 9.0° | 27.5° | yes |
| 20/20 zig-zag 1st overshoot | 14.7° | 25° | yes |
| Crash-stop track reach | 17.9 L | 15 L | **no** |

The crash stop fails because astern thrust is an assumption (60 % of
ahead, independent of speed). Speed loss in a steady hard-over turn (to 23 %
of approach speed) is probably larger than for a real ship. Both are known
limitations. Passing IMO numbers shows plausibility, **not** validity.

## 9. Omitted effects (most important for berthing first)

1. Shallow water and bank/quay effects. Near a quay, under-keel clearance is
   small, which can multiply sway damping and added mass several times. **Most
   important omission for berthing.**
2. Propeller walk (single-screw transverse force, strong when going astern).
3. Thrust depending on ship speed (thruster loss with speed IS modelled, simply).
4. Fender contact and mooring line dynamics.
5. Squat; detailed wave-induced motion (waves are only a simplified periodic force); wind uses assumed quasi-static coefficients.
6. Rudder at very low axial flow: the flow-angle term can reach ~45° in pure cross-flow, outside the validity of the lift formula, and there is no stall model. The resulting forces are small (~0.1 kN against 70 kN of thrust), but a heading-hold is needed in low-speed tests (see the lateral-translation check).
7. Sensor noise and actuator delay (tested only in robustness scenario R4), tug interaction.

## References
1. Fossen, T. I. (2021). *Handbook of Marine Craft Hydrodynamics and Motion Control*, 2nd ed. Wiley.
2. Clarke, D., Gedling, P., Hine, G. (1983). The application of manoeuvring criteria in hull design using linear theory. *Trans. RINA* 125, 45–68.
3. Yasukawa, H., Yoshimura, Y. (2015). Introduction of MMG standard method for ship maneuvering predictions. *J. Marine Science and Technology* 20(1), 37–52.
4. ITTC (1957). Model–ship correlation line.
5. Molland, A. F., Turnock, S. R., Hudson, D. A. (2017). *Ship Resistance and Propulsion*, 2nd ed. CUP.
6. IMO (2002). Resolution MSC.137(76), Standards for Ship Manoeuvrability.
7. SOLAS Chapter II-1, Regulation 29 (steering gear).
8. Hoerner, S. F. (1965). *Fluid-Dynamic Drag*.
9. Molland, A. F., Turnock, S. R. (2007). *Marine Rudders and Control Surfaces*. Butterworth-Heinemann.

> Before the final report, verify each reference against the original
> (page numbers, exact formula). Formulas here were reproduced from
> secondary sources (mainly Fossen 2021).
