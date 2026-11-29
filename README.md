# Heterogeneous Trajectory Prediction and Social Navigation for Construction Site Robots

**Project page:** <https://noahleegithub.github.io/construction-site-social-nav/> · the page source lives in [`docs/`](docs/).

One robot navigates a **graph-structured construction
worksite** toward a goal while `5 <= M <= 19` heterogeneous agents work at and
travel between stations. Agents are **humans** (unicycle dynamics) or **vehicles**
(bicycle dynamics); they alternate between working and moving, have vision cones
and blindspots, and avoid one another with **ORCA** reciprocal collision
avoidance. The robot
observes agent histories, forecasts their futures
(ADE / FDE), plans a socially compliant path, and is evaluated both in the native
simulation and on the **Robotarium** simulator.

Code map:

| Section | Topic | Where |
|---|---|---|
| 2 | Problem formulation, Eqs. (1)–(3) | `metrics.py`, `config.py` |
| 3 | Environment simulation | `env.py`, `entities.py`, `graph.py`, `dynamics.py` |
| 4 | Joint predictor + planner (MotionDiffuser-style) | `predict/`, `planner/joint.py` |
| 5 | Evaluation, baselines, ablations | `evaluate.py`, `trials.py`, `render_metrics.py`, `scripts/` |
| — | Robotarium validation | `robotarium/` |

## Status

Development proceeds in three vertical slices. **All three are complete**:

- Scale-invariant worksite generator (graph, workstations, 5–19 agents).
- Heterogeneous closed-loop simulation (unicycle humans, bicycle vehicles,
  working/moving state machine, ORCA reciprocal avoidance, FOV/blindspot sensing).
- **Per-agent visibility profiles**: humans carrying loads, randomized
  attentiveness and blind geometry, a continuous `V(r,θ)` field, and a
  directional 2-D BEV RDF (`perception.py`).
- Metrics: ADE / FDE (Eq. 1), barrier terms `h_S`/`h_C` (Eq. 2), cost `J` (Eq. 3).
- Predictors: **constant velocity**, a **reduced Trajectron++** (RNN + discrete
  latent, bivariate-Gaussian decoder, 20 modes, trained on its deployed prior
  mixture), and a **MotionDiffuser-style conditional diffusion** model with a
  standardised CV residual, both jointly over all agents *and* the robot.
- **Joint predictor + planner** with multimodal prediction, safety constraints
  projected **inside reverse diffusion**, a per-type `D_S`/`D_C` mode-mass-gated
  hard-constraint filter, targeted escape manoeuvres, and the `oracle`
  perfect-knowledge variant.
- Open-loop evaluation harness and a **benchmark of ADE/FDE vs horizon `H` and
  agent count `M`**, plus manoeuvre-stratified diagnostics (straight/turn/start/
  stop/interaction).
- Randomized-trial **planner evaluation**: comparison against the fixed-radius
  baseline, a `lambda_1` sweep, and a failure/hard-case study.
- Robotarium bridge (all entities as Robotarium robots) and social-navigation demos,
  with either the fixed-radius or the joint planner.
- Static + animated rendering, and a test suite.

## Install

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
# The Robotarium simulator ships from GitHub, not PyPI:
.venv/bin/pip install "git+https://github.com/robotarium/robotarium_python_simulator"
```

Learned predictors need PyTorch:

```bash
.venv/bin/pip install -e ".[ml]"        # CPU wheel, or:
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
```

## Quick start

```bash
# Render a static worksite figure (writes figures/scene.{png,pdf}, scene_arena.png)
python -m construction_nav scene --seed 0 --agents 7
python -m construction_nav scene --seed 0 --total-agents 20   # 19 agents + robot

# Run one closed-loop trial and plot the paths (add --animate for a GIF)
python -m construction_nav trial --seed 0 --agents 7 --planner joint --animate

# MotionDiffuser-style schematic figures
python -m construction_nav predictions --seed 0

# Train the learned predictors and plot their training curves
python scripts/train.py --agents 7 --epochs 40

# Benchmark ADE/FDE vs horizon H and agent count M (writes figures/benchmark*.png)
python scripts/benchmark.py --agents 5 7 9 --epochs 40

# Evaluate the planners: comparison, lambda_1 sweep, failure cases
python scripts/evaluate_planners.py --agents 7 --trials 32

# Planner ablations: mode count, blindspot weight, off-road weight
python scripts/planner_ablations.py --agents 7 --trials 16

# Directional blindspot RDF figure
python scripts/make_rdf.py --scenes 12 --agents 9

# Social-navigation demos on the Robotarium (--planner joint for the learned policy)
python -m construction_nav robotarium --agents 5 --planner joint --seeds 24 --json figures/robotarium_demo.json

# Download the CMOT validation clips and render a real-world demo
python scripts/download_cmot.py --splits val
python scripts/cmot_demo.py --sequence 0022

# Regenerate every static figure at once
python scripts/make_figures.py --out-dir figures --animate
```

## Environment

A worksite is generated from a seed by `generate_scene`:

- **Junctions** — neutral interior vertices, connected by a shared corridor mesh
  (a Euclidean spanning tree plus extra loop edges).
- **Workstations** — degree-1 leaves (human or vehicle) attached by a single
  spoke. They are sampled uniformly from a **peripheral square ring** (the whole
  arena outside a central disk, including the corners), so the walkable network
  spans the site instead of a thin annulus. Human corridors are narrow (3 m at
  60 m scale), vehicle corridors wide (9 m), and mesh corridors shared. The
  number of workstations grows with the agent count so every agent gets its own
  start station plus three human stations reserved for the robot (its start and
  two goals); agents never start or settle at a reserved station. When two
  agents share a destination they take berths either side of its spoke, still
  inside the corridor, so nobody stacks or steps off the walkable area.
- **Agents** — `5 <= M <= 19` (6–20 entities including the robot), each holding
  two same-kind workstations and cycling `working -> moving -> working`. Humans
  are unicycles (`v`, `omega`); vehicles are bicycles (`v`, `delta`,
  `omega = v tan(delta) / L`). Each agent has its own sampled cruise speed,
  acceleration limit and time-varying pace factor.
- **Robot** — a unicycle that visits **two goals per trial**: the farthest-apart
  pair of human workstations, then the workstation farthest from that first goal
  (excluding the start, so the second leg crosses the site instead of retracing
  the first). Those stations are reserved from agent destinations, so the robot
  is not permanently blocked by a worker standing on its goal. Trials run until
  both are visited, which gives the crowd time to produce genuine interactions.

### Scale invariance

Every length and speed is derived from the arena size via
`config.Layout.for_arena(arena)`, relative to a 60 m reference site. So
`arena=60` is the reference construction site, and `arena ≈ 3` is a
geometrically and dynamically similar miniature that fits the Robotarium arena
(3.2 m x 2.0 m) with its ~0.11 m robots. Time, angles, and controller gains are
not scaled. This is what lets the same code run the large simulated experiments
and the hardware-scale Robotarium demos.

## Dynamics and social behaviour

| Quantity | Humans | Vehicles |
|---|---|---|
| Model | unicycle | bicycle (`omega = v tan(delta)/L`) |
| Cruise speed (sampled per agent) | 0.9–1.9 m/s | 0.6–1.4 m/s |
| Acceleration limit (sampled) | 0.5–2.0 m/s² | 0.3–0.9 m/s² |
| Turn limit | 120 deg/s | 30 deg steering |
| Collision radius `D_S` | 0.4 m | 1.5 m |
| Safety radius `D_C` | 1.2 m | 3.0 m |

(Radii/speeds at the 60 m reference scale; all scale linearly with the arena.
Site vehicles are deliberately slower than people.)

Each agent samples its own cruise speed and acceleration limit from those
ranges at spawn, so a scene is heterogeneous rather than one speed per kind. A
multiplicative pace factor `g` follows an Ornstein–Uhlenbeck process while the
agent is moving (`g` is clipped to `[0.6, 1.0]` and resets to a new trip-level
value at each station departure), and the desired speed is approached through
the acceleration limit rather than applied instantaneously. The factor only
slows an agent below its cruise speed, so `nominal_speed` remains the hard cap
used by ORCA.

Agents follow their route by pure pursuit, then project the preferred velocity
through **ORCA** (optimal reciprocal collision avoidance). Every agent builds
half-plane constraints against all neighbours within `orca_neighbor_dist` and
picks the velocity closest to its preferred one that satisfies them, by exact
enumeration of the feasible polygon's vertices.

How the recovery vector is split:

- **Vehicles take 20 %** against a human, so the human does the other 80 %:
  everyone still yields to vehicles. Like kinds split 50/50.
- **A stationary neighbour** (e.g. someone working at a station) cannot
  reciprocate at all, so the moving agent takes the whole recovery — otherwise a
  20 %-responsibility vehicle would drive straight through a parked worker.
- **The robot** is treated as a human for this split, and joins a human's
  constraint set scaled by that human's **visibility** of the robot: the FOV
  cone, the blind sector, the load profile and the sampled attentiveness.

Three details make ORCA work with nonholonomic bodies:

- **Two-phase update.** `step()` freezes a snapshot (poses, velocities, radii)
  before commanding anyone; otherwise later agents would react to earlier
  agents' *new* velocities and reciprocity would break.
- **Reachable-velocity scaling.** A unicycle can only move along its heading, so
  a velocity the steering cannot realise within one step is scaled down instead
  of being driven at full speed — this is what stops a saturated-steering
  vehicle creeping into the obstacle it is turning away from. A bicycle cannot
  steer at zero speed, so vehicles keep a 50 % crawl rather than stalling.
- **Coarse-step margin.** At the 0.5 s timestep a human covers 0.7 m per step, so
  `ORCA_SAFETY_MARGIN_REF` (0.35 m) keeps the combined radius above a step of
  travel.

**Humans yield to the robot when it is inside their field of view; vehicles hold
their path** (Section 3). Every agent carries a direction-dependent blindspot:
a near blind cutoff in the forward sector, a larger one behind, an angular
visibility factor, and a handoff trough. Profiles are sampled per agent.

| Quantity | Value (60 m reference) |
|---|---|
| ORCA time horizon | 4.0 s (not scaled) |
| Neighbour radius | 6 m |
| Combined radius | `max(D_S_i, D_S_j) + 0.35 m` |
| Responsibility | vehicle 20 % / human 80 %; like kinds 50/50; 100 % vs a stationary neighbour |

### Blindspot / visibility model

Each human/vehicle gets a `PerceptionProfile` drawn at spawn:

- humans may carry a load (`P = 0.35`), which widens the blind half-angle
  (40° -> 60° base) and pushes the occluded cutoff from 2.6 m to 3.4 m;
- vehicles use an 80° base blind sector with a 4.0 m occluded cutoff;
- attentiveness is sampled per agent (`~0.35-1.0`), scales the whole visibility
  field, and therefore also the share a human takes in ORCA;
- blind half-angle, open/occluded cutoffs, residual visibility and trough
  parameters receive per-agent jitter;
- vehicles get a **bonnet occluder** (25–35° wide, 2.6–3.2 m ahead) and carrying
  humans get an **offset load occluder** (20–40° wide, 2.2–3.0 m ahead). They are
  range-limited, so visibility recovers beyond the occluder.

The continuous field is

```text
V(r, θ) = attentiveness · A(θ) · H(r − r_blind(θ)) · T(r)
          · Π_s [1 − depth_s · S_s(r, θ)]
```

where each `S_s` is a smooth angular/radial window. Occluders compose
multiplicatively, so overlapping bonnet/load sectors deepen the blind region.

The learned predictors receive the analytic scalars `(r/R, sin θ, cos θ, V,
r_blind/R, in_blind, attentiveness, carrying, blind_half/π, r_occluded/R)`.
The first pass gives the predictor the sampled **oracle profile**; the
deployable version would see only carrying/geometry or infer attentiveness.
The planner adds a predicted-blindspot exposure term (`lambda_blind = 0.5`),
using each forecast mode's future heading. The RDF figure is
`figures/rdf_visibility.png` (`python scripts/make_rdf.py`).

### Agent motion is ORCA-only

Agents avoid one another with **pure ORCA reciprocity** — there is no social-force
layer and no positional de-overlap correction. ORCA is a continuous-time velocity
guarantee, so at `dt = 0.5 s` a pair can briefly touch or overlap in dense scenes
(a vehicle with a 4.3 m turning circle, two agents converging on one berth, or a
head-on deadlock). That is measured, not corrected:

- `ConstructionEnv.n_agent_overlap_steps`, `n_agent_overlap_events`, and
  `max_agent_penetration` record every agent–agent body overlap; the trial harness
  reports the per-trial means in `figures/planner_eval.json`.
- `M = 19` is a deliberate stress case: pure ORCA leaves the most overlap there.
  The benchmark uses `M = 5, 7, 9`; the dense result is reported rather than hidden.
- **The robot is excluded from any agent-side correction** (there is none); its
  contacts with agents are the quantity under evaluation, so they are never
  suppressed.
- Agents are clamped to the arena each step. Without a wall they could be nudged
  out and then drift, and any later correction would snap them home from metres
  away.

## Metrics

- `ade(pred, gt)` / `fde(pred, gt)` — mean / final displacement error.
- `min_ade` / `min_fde` — best-of-K over multimodal samples (K=1 for unimodal).
- `h_S = ||p_R - p_m||^2 - D_S^2` (hard, `>= 0`), `h_C = ||p_R - p_m||^2 - D_C^2`
  (safety), per Eq. (2).
- `J = T_travel + lambda_1 * sum_m integral max(0, -h_C^m) dt
  + lambda_2 * T_freeze + lambda_3 * integral max(0, margin - road_margin) dt`
  (Eq. 3 extended with the off-road term) via
  `metrics.navigation_cost` / `summarize_trial`.
- `road_margin` is positive inside the road union and non-positive off-road; the
  generated sites build it from corridor widths, while CMOT replays use their
  road/walkable polygons (`construction_nav/map.py`). The
  buffer is `ROAD_MARGIN_FRAC * arena`; the integral and time off-road are
  reported per trial.

## Predictors

All learned predictors consume the shared `Observation` (agent histories, poses,
kinds, states) and return `PredictorOutput(mean, samples, weights)` for the `M`
agents over a horizon `H`. They are **joint** over `N = M + 1` entities — the
agents *and* the robot — and **scale-free**: positions are normalised by the arena,
so one model covers the 60 m site and the miniature Robotarium site.

### Dataset (`data/`)

`data.generate` rolls out randomized scenes under the nominal policy and slices
each rollout into observation windows for all `N` entities:

```
hist    (N, T, 2)   past positions / arena
future  (N, H, 2)   true future positions / arena
kind    (N,)        human / vehicle / robot
state   (N,)        working / moving
map     (N, G, G)   ego-centric road/off-road patch / context
```

The map patch is heading-aligned and centred on each entity; positive values are
on-road, negative off-road, zero at the edge. It is the explicit environment
input the predictors lacked before: a GRU/transformer token alone cannot know
where the corridors are.

Train/val/test datasets use disjoint seeds, and generation is pure `numpy` so the
core package keeps working without PyTorch.

### Diffusion (`predict/diffusion.py`)

A deliberately small MotionDiffuser: a GRU history encoder (history + last
position + velocity + kind/state embeddings), a small CNN encoder for the local
road/off-road patch, and a transformer block over the `N` entity tokens — that
self-attention is what makes the forecast *joint* — and a DDIM sampler returning
`K` samples. The map branch is shared by both learned predictors. Three design
choices matter on a CPU budget:

- **x0-prediction** (not noise-prediction), which is far more stable for a small
  model and few sampling steps;
- a **cosine noise schedule**, so the final step really is pure noise;
- the network diffuses the **residual over a constant-velocity prior**, so it
  starts from the CV baseline's accuracy and spends its capacity on the
  interaction-driven corrections that make the forecast multimodal.

The residual is standardised to unit variance (`target_scale` in the
checkpoint), which is the usual trajectory normalisation for diffusion. Without
it the arena-normalised residual has a standard deviation of only ~0.03 while the
noise is O(1), so the denoiser is trying to recover a signal that is a few
percent of the noise. Training also uses a warm-up + cosine LR schedule and
early stopping on the validation loss.

### Reduced Trajectron++ (`predict/trajectron.py`)

An in-repo, much smaller Trajectron++-style predictor: the same joint encoder, a
**discrete latent** over interaction modes, and a per-entity decoder that emits a
**bivariate Gaussian** per future step. The deployed predictor is the prior
mixture `p(y|h) = sum_k p(z_k|h) p(y|h,z_k)`, so training optimises that exact
marginal likelihood over the 20 modes; the Gaussian variance has a floor to stop
the NLL being bought with over-confidence. The posterior encoder is retained for
an ablation, but not used for the deployed model, because training on
`q(z|history, future)` leaks the future and leaves the prior modes uncalibrated.
Validation and early stopping use the same marginal NLL plus best-of-K ADE, so
the reported curve is the model that `predict()` actually deploys. Futures are
standardised to unit variance; inference returns one trajectory per mode with the
prior's mode probabilities as weights.

## Planner: joint predictor + planner

`planner/joint.py` implements the coupled predictor+planner. At every
step it:

1. **Predicts** the agents with the multimodal predictor (constant velocity,
   reduced Trajectron++, or diffusion). In `safety_diffusion` mode the diffusion
   sampler is *conditioned* on the robot's intended route plan — the joint sample
   is inpainted so the robot row is pinned and the agents are generated
   conditioned on it — and the robot's rows are projected onto the hard-constraint
   safe set **inside reverse diffusion**. Safety is therefore injected into the
   sampling process rather than checked only afterwards, which is the
   MotionDiffuser-style coupling.
2. **Proposes** a small set of local manoeuvres by integrating the unicycle along
   the graph route at several speed scales and heading offsets. When an agent has
   already walked inside the robot's `D_S`, it adds turn-in-place and wide-arc
   escape candidates; these are gated on the measured state so they do not create
   a local minimum during normal navigation.
3. **Scores** each manoeuvre with the Eq. (3) ingredients against every predicted
   mode and the *per-type* `D_S` / `D_C`: a progress term (travel-time proxy),
   `lambda_1 * sum max(0, -h_C)`, `lambda_2 * T_freeze`, the off-road deficit
   `lambda_3 * sum max(0, margin - road_margin)` along the candidate path, and a
   hard-constraint test gated on the **probability mass** of violating modes (a
   single low-weight diffusion sample cannot freeze the planner).
4. **Filters** the chosen command through a reactive clearance guard that scales
   the speed to zero as the clearance to any agent vanishes, enforcing the hard
   constraint against the *real* state even when the forecast is wrong. If no
   manoeuvre is feasible it maximises clearance instead of progress.

`oracle=True` replaces the predictor with perfect future knowledge, giving the
perfect-knowledge planner; combined with the `predictor=` variants this
is exactly the "predictor quality vs planner" ablation.

## Baselines

Five planners are compared in `figures/planner_comparison.png`. Three
answer different questions; two are perfect-knowledge references that show what
the same controller could do if prediction were free.

- **Path following** (`planner=None`) — the robot tracks a point `lookahead`
  metres ahead on its route using the same pure-pursuit law the agents use to
  follow theirs, with no avoidance layer at all. This is the floor: whatever
  collision and intrusion remain is what the crowd does to a robot that does not
  react.
- **ORCA** (`planner.OrcaPlanner`) — **the headline baseline**. The robot runs
  the *same* reciprocal-avoidance policy as every other agent, with its
  preferred velocity taken from its graph route. It gets no forecast, only the
  current snapshot of poses and velocities, and it takes the human side of the
  responsibility split (so it yields to vehicles). This answers "why not just be
  a well-behaved peer?".
- **ORCA + Constant Velocity forecasting**
  (`planner.OrcaPlanner(forecast=ConstantVelocityPredictor(...))`) — the same
  planner, with each neighbour contributing *both* its current half-plane and
  one at the position constant velocity predicts for it. Nothing about the
  controller changes, so the difference against plain ORCA isolates the value of
  having a future at all. It needs no checkpoint.
- **fixed-radius avoidance + perfect trajectory forecasting**
  (`planner.FixedRadiusPlanner(use_oracle=True)`) — the robot follows its route
  and, for each agent, adds a repulsive velocity for the closest point of that
  agent's *true* future trajectory (from an oracle rollout) inside a fixed
  radius `D_C`. It has no candidate manoeuvres, no cost function and no safety
  filter, so it answers a narrower question than the next row: **how much does
  simply knowing the future buy, with the cheapest possible controller?**
  (`use_oracle=False` swaps the oracle for the constant-velocity predictor.)
- **MPC + perfect trajectory forecasting** (`planner.JointPlanner(oracle=True)`)
  — the full planner from Section 4 with the predictor replaced by ground truth:
  12 candidate manoeuvres (4 speed scales x 3 heading offsets) scored by Eq. (3)
  against every agent's true future, infeasible candidates discarded, and a
  reactive guard on the chosen command. Same privileged input as the row above,
  better controller, therefore the **upper bound** for the learned rows that will
  replace it.

## Evaluation

`evaluate.evaluate_predictor` scores any predictor on closed-loop rollouts:
the environment is advanced under the nominal policy, the predictor is asked to
forecast at each step, and its forecast is compared with the positions the rollout
actually visited (open-loop evaluation, exactly how the training data was built).
Multimodal predictors are scored with best-of-`K` (`min_ade` / `min_fde`). The
diffusion sampler is stochastic, so `run_trial` and `evaluate_predictor` seed the
torch RNG from the scene seed: repeated evaluations are reproducible and paired
planners see the same sampling noise.

`scripts/benchmark.py` sweeps the **forecast horizon `H`** and the **agent count
`M`**, training one diffusion and one Trajectron++ model per `M` and scoring both
against the constant-velocity baseline. It writes `figures/benchmark_horizon.png`,
`figures/benchmark_agents.png`, and `figures/benchmark.json`.

Representative numbers (held-out test scenes, best-of-`K`, metres, `M = 7`):

| model | ADE `H=1` | ADE `H=4` | ADE `H=16` | FDE `H=16` |
|---|---|---|---|---|
| constant velocity | 0.06 | 0.19 | 1.13 | 2.66 |
| trajectron++ (reduced) | 0.19 | 0.40 | 1.27 | 2.46 |
| diffusion (`K=6`) | **0.06** | **0.13** | **0.73** | **1.72** |

The diffusion model is the best aggregate predictor: at `H=16` it is about
33–35% lower than constant velocity across the tested crowd densities (`M=5`:
0.63/1.49 vs 0.95/2.24; `M=9`: 0.73/1.71 vs 1.09/2.59). The reduced
Trajectron++ is close to constant velocity in aggregate and strong on turns,
starts and stops. It is kept as a like-for-like multimodal baseline, not as a
state-of-the-art result.

`scripts/stratified_eval.py` breaks the aggregate ADE down by manoeuvre. On eight
held-out seeds (`M=7`, best-of-`K`, metres):

| subset | `H=8` CV | `H=8` diffusion | `H=8` Trajectron++ | `H=16` CV | `H=16` diffusion | `H=16` Trajectron++ |
|---|---|---|---|---|---|---|
| all | 0.47 | **0.29** | 0.51 | 1.23 | **0.77** | 0.98 |
| straight | 0.33 | **0.24** | 0.74 | 0.83 | **0.59** | 1.25 |
| turn | 1.90 | 1.46 | **1.12** | 3.67 | 2.63 | **2.19** |
| static | 0.39 | **0.16** | 0.18 | 1.05 | **0.54** | 0.52 |
| start | 0.86 | 0.69 | **0.54** | 1.66 | 1.26 | **0.98** |
| stop | 3.11 | 2.30 | **0.45** | 5.83 | 3.76 | **0.68** |
| interaction | 1.33 | **0.82** | 0.85 | 3.26 | **2.35** | 2.48 |

The diffusion model's advantage is not confined to turns: it also reduces the
short-horizon error on straight and static windows. Trajectron++ is strongest on
turns, starts and stops (where its 20 modes help) but pays for it on straight
windows. The corresponding chart is `figures/stratified_eval.png`.

### Planner evaluation

`scripts/evaluate_planners.py` runs the checkpoint-free planners and the learned
planners on the same randomized sites (out-of-sample seeds 100-131, `M = 7`, two
goals per trial) and reports Eq. (3). 32 trials each; the bars in
`planner_comparison.png` carry bootstrap 95% confidence intervals:

| planner | prediction | role | success | contact events | (steps) | `J` | travel (s) | intrusion | blindspot (s) |
|---|---|---|---|---|---|---|---|---|---|
| Path following | none | floor, not counted as a baseline | 100% | 10 | 28 | 91.35 | 83.9 | 5.78 | 4.2 |
| **ORCA** | none | **baseline** | 100% | **0** | 0 | **90.81** | 84.3 | 4.89 | 4.5 |
| ORCA + Constant Velocity forecasting | constant velocity | isolation control: prediction inside a fixed reactive planner | 100% | **0** | 0 | 90.75 | 84.7 | 4.34 | 4.7 |
| fixed-radius avoidance + perfect trajectory forecasting | perfect | reference: perfect knowledge, cheapest controller | 100% | 0 | 0 | 97.50 | 89.3 | 5.87 | 6.0 |
| MPC + perfect trajectory forecasting | perfect | Eq. (3) upper bound on the same controller as the learned rows | 100% | 1 | 36 | 108.34 | 91.4 | 6.94 | 4.0 |
| joint planner (constant velocity) | constant velocity | learned controller with a kinematic forecast | 100% | 3 | 46 | 110.60 | 91.7 | 8.46 | 4.0 |
| **joint planner (diffusion)** | diffusion | **learned planner** | 100% | **3** | **47** | **110.76** | 91.8 | 8.53 | 3.9 |
| joint planner (Trajectron++) | Trajectron++ | second learned predictor | 100% | 1 | 4 | 101.74 | 90.4 | 1.91 | 3.4 |
| joint planner (diffusion + safety diffusion) | diffusion | safety projected inside reverse diffusion | 100% | 3 | 46 | 110.63 | 91.7 | 8.48 | 3.8 |

The first five rows are checkpoint-free; the last four use the learned models.
Every planner reaches both goals, so the differences are in safety and cost.
Off-road integrals (m·s, `lambda_3 = 2`) are 0.82 (path following), 0.81 (ORCA),
1.18 (fixed-radius oracle), 4.62 (MPC oracle), and 4.79 (joint diffusion): the
learned planner stays close to the MPC oracle on road compliance, and the
off-road term contributes about 9.6 to its `J`.

`contact events` counts one incident per agent per contact episode -- an agent
held inside the hard radius for ten consecutive steps contributes one event, not
ten. `(steps)` is the number of 0.5 s control steps in which *any* agent was
inside its hard radius; the ratio of the two is the mean duration of an incident.
The hard radius is the agent's `D_S` (0.4 m human, 1.5 m vehicle), measured
centre-to-centre from the robot. Agent-agent overlap is separate from robot
contact and is reported in `planner_eval.json`
(`mean_agent_overlap_steps`, `mean_max_agent_penetration`); pure ORCA cannot
prevent it in dense scenes. The `blindspot (s)` column is the mean time the robot
spent inside any agent's rear blind sector or a front bonnet/load occluder.

Pure-ORCA agents are less deferential than before: vehicles take 20 % of the
recovery, and humans take only the share their visibility and attentiveness
allow. ORCA remains the cheapest planner at `J = 90.81`, but it respects only the
instantaneous snapshot. The Trajectron++ planner is now the strongest learned row
(`101.74`, intrusion `1.91`, 1 contact); the perfect-knowledge MPC row is
`108.34` / `6.94` / 1 contact, and the diffusion planner is `110.76` / `8.53` / 3
contacts. The diffusion planner’s V-based blindspot cost is not helping on these
scenes; the safety-diffusion variant only marginally improves it
(`110.63` / `8.48`). This is a real regression in the planner result, not a
rounding difference.

**Hypothesis outcome.** The original expectation was that the diffusion planners
would be the best learned planners, second only to MPC + oracle. The evaluation
does not support that on these harder scenes: Trajectron++ is the strongest
learned planner, diffusion is roughly tied with the CV planner, and even the
perfect-knowledge MPC row is worse than Trajectron++ on `J`. The ablation shows
that mode count and `lambda_blind` are not the cause; the dominant term is
off-road exposure, and the diffusion/MPC rows take costly detours under the
current scoring. This should be treated as a negative result for the original
hypothesis, not as a small numerical difference.

The 32-seed failure scan (seeds 100-131) still reaches every goal. Its hardest
case is seed 108: one contact and a 193 intrusion integral; seeds 118, 116 and
117 are shorter contacts or contact-free hard cases. `figures/failure_cases.png`
shows the four.

The **predictor-quality ablation** is the four joint rows against the two
perfect-knowledge rows: better forecasts produce lower cost and lower intrusion.
The **planner ablation** is MPC + perfect forecasting versus the learned rows.

Sweeping `lambda_1` (diffusion planner, 32 seeds, diffusion sampling seeded per
trial) is **not monotone** after the V-based blindspot cost was added. With the
reactive guard, `J` is `109.35` at `lambda_1 = 0` (intrusion `8.70`), `103.60` at
`0.5` (intrusion `3.08`), `110.76` at `1.0` (intrusion `8.53`) and rises to
`113.61` at `5.0`. Without the guard the range is `102.07-106.51`. The default
`lambda_1 = 1` is not the best setting on these scenes; this needs tuning rather
than being presented as a clean trade-off.

### Planner ablations

`scripts/planner_ablations.py` runs the same 16 hard seeds (100–115) across
mode count, `lambda_blind` and `lambda_offroad`. The short labels are
`d6/d20` = diffusion `K=6/20`, `t20` = Trajectron `K=20`, `lb` = `lambda_blind`,
`lo` = `lambda_offroad`:

| config | J | travel | intrusion | off-road | contacts |
|---|---:|---:|---:|---:|---:|
| ORCA | **90.67** | 84.8 | 4.72 | 0.60 | 0 |
| fixed-radius oracle | 99.34 | 90.0 | 6.84 | 1.23 | 0 |
| t20 lb=0.5 | 101.93 | 91.6 | **1.15** | 4.42 | 0 |
| t20 lb=0 | 102.17 | 91.7 | 1.13 | 4.51 | 0 |
| d6 lb=0 lo=0 | 107.11 | 91.0 | 14.89 | 29.54 | 1 |
| d6 lb=0.5 lo=0 | 107.15 | 91.0 | 14.90 | 29.72 | 1 |
| CV lb=0 lo=0 | 107.34 | 91.1 | 14.97 | 29.78 | 1 |
| d20 lb=0 lo=0 | 107.18 | 91.0 | 14.94 | 28.37 | 1 |
| d20 lb=0.5 lo=0 | 107.82 | 91.1 | 15.40 | 28.49 | 1 |
| MPC oracle lb=0.5 | 116.21 | 93.8 | 12.45 | 4.27 | 1 |
| CV lb=0 lo=2 | 116.42 | 93.7 | 12.47 | 4.40 | 1 |
| d6 lb=0 lo=2 | 116.70 | 93.8 | 12.59 | 4.46 | 1 |
| d20 lb=0.5 lo=2 | 116.80 | 93.8 | 12.51 | 4.58 | 1 |

Three things are visible:

- **`lambda_offroad` dominates the ranking.** Setting it to zero drops `J` by
  about 9 points, but the off-road integral explodes from ~4.5 to ~29 m·s, so
  the “improvement” is just unpriced road departure. With `lambda_offroad = 2`
  the learned planners all sit near 116, while ORCA stays at 90.7.
- **Mode count is not the explanation.** `K=6` and `K=20` are within 0.2 J and
  0.1 intrusion of each other; `lambda_blind` 0 vs 0.5 is similarly small. The
  earlier “more modes is better” hypothesis is not supported on these seeds.
- **Trajectron++ is the real outlier.** It reaches intrusion ~1.1 with no
  contacts at ~102 J, while CV/diffusion sit at ~15 intrusion and 1 contact on
  the same seeds. Predictor quality matters for the controller; diffusion’s
  forecasts are not giving the candidate scorer a good enough safety signal on
  these hard seeds.

The corresponding figure is `figures/planner_ablations.png`; the JSON keeps
per-planner chosen-manoeuvre counts (`route`, `slow`, `offset`, `stop`,
`escape_turn`, `escape_arc`) to show whether a high cost comes from route
following or defensive detours.

## Robotarium

`construction_nav.robotarium` maps the worksite into the Robotarium arena with a
single uniform scale and instantiates **the robot and all `M` agents as
Robotarium unicycle robots**. Agents are driven by the same route-following and
ORCA avoidance controller; vehicles are represented by their curvature-equivalent
turn rate `omega = v tan(delta)/L`. Two approximations are documented:

1. The Robotarium only simulates unicycles, so bicycle vehicles are reduced to a
   unicycle with the matching instantaneous turn rate.
2. The Robotarium's robots are ~0.11 m in diameter and cannot shrink, so a
   miniature site (`arena = ROBOTARIUM_ARENA = 3 m`) is used and every agent's
   collision radius is *floored at the Robotarium's robot diameter* in site
   units (`robotarium_scene`), with safety radii keeping their reference
   `D_C / D_S` ratio. Without the floor the scaled agents would be far smaller
   than the physical robots and the simulator's collision checks would fire
   constantly.

`run_robotarium_trial` runs the loop, applies the unicycle **barrier
certificate** (`barrier_mode="all"` by default, since on hardware every agent is
a physical robot), and reports both the site-frame metrics and the Robotarium's
own `debug()` validation counters.

Demo cases are made reproducible and meaningful rather than arbitrary: the
shipped figures use **pinned seeds** (10, 15, 2) that were confirmed to reach on
both the site frame and the Robotarium with zero validation violations. For
exploratory runs, `rank_seeds` scans a wider set and ranks candidates by a cheap
site-frame trial (goal reached, zero collisions, closest encounter of the
requested kind); `--seed` pins one seed and `--seeds N` scans more candidates
(the slower vehicles make a wider scan worthwhile). The shipped
`figures/robotarium_demo.json` records the seed, the minimum encounter distance,
the site metrics, and the Robotarium validation for each case. Pass
`--planner joint` to drive the robot with the joint planner instead of the
fixed-radius baseline.

### Run on hardware

`construction_nav.robotarium.submission` is an unattended entry point for the
Robotarium web portal. It runs the shipped `social_navigation` case (seed 11,
five agents) with the fixed-radius baseline, initialization enabled, the barrier
certificate on every GRITSBot, and writes `robotarium_result.npy`,
`robotarium_poses.npy`, and `site_trajectories.npy` to the working directory.

The run enables the simulator figure (`show_figure=True`) because the Robotarium
scales that figure to the testbed and projects it onto the arena floor. The
submission draws the construction site into the same axes (corridors,
workstations, planned route, start, and goal) so the floor shows the worksite, not
just six anonymous robots. If the portal cannot create a figure, the bridge warns
and retries headless so the experiment data is still produced. The portal log's
`Unable to import Axes3D` warning is harmless: the simulator renders a 2D axes,
and no 3D projection is used. The submitted hardware artifact uses the
fixed-radius baseline and predates the map-aware predictors; the map-aware
planner is evaluated in simulation.

Build the single upload file and run the exact generated code locally first:

```bash
python scripts/build_robotarium_submission.py
python dist/robotarium_submission.py
```

The artifact is one self-contained `.py` file. The portal does not accept
archives and rejects directory uploads, so upload only this file and select it
as the main file. The local run must finish with `reached_goal: true` and zero
`robots_too_close`, `robots_outside_boundaries`, and
`exceeded_actuator_limits` in `robotarium_result.npy`.

Then submit `dist/robotarium_submission.py` at
<https://www.robotarium.gatech.edu/experiment> with an estimated duration of
120 seconds and 6 robots. The portal verifies the submission in simulation,
runs it in its first-come-first-served hardware queue, and returns the overhead
video and the data files (`robotarium_result.npy`, `robotarium_poses.npy`, and
`site_trajectories.npy`). All six entities are physical robots, so this is a
robot-only proxy for the heterogeneous site; the learned joint planner is not
yet a hardware target because it needs PyTorch and a checkpoint.

## Figures

`figures/` is regenerated with `scripts/make_figures.py`,
`scripts/train.py`, `scripts/benchmark.py`, `scripts/evaluate_planners.py` and
`python -m construction_nav robotarium`.

- `scene.{png,pdf}` — static worksite with zoning, sensing, and routes.
- `scene_arena.png` — arena-only backdrop used behind overlays.
- `env_steps.png` and `env_steps/0*.png` — how a scene is built, layer by layer:
  arena and hazard field, junction graph, walkable corridors, workstations,
  agents with vision/blind spots, then the robot and its planned route.
  Regenerate with `python scripts/make_env_steps.py --out-dir figures`.
  Corridors are drawn as plain walkable space; which agent types may use which
  corridor is a routing constraint in `graph.adjacency`, not a visual attribute.
- `pipeline.{png,pdf}` — MotionDiffuser pipeline schematic.
- `diffusion_sequence.{png,pdf}` — reverse-diffusion schematic.
- `trial.{png,pdf,gif}` — closed-loop trial paths / animation (planned route,
  executed path, two goals). Regenerate with
  `python scripts/make_figures.py --planner orca --animate`.
- `simulation_heterogeneity.gif` — M=9 ORCA scene showing per-agent cruise
  speeds, acceleration limits and the time-varying pace factor. Regenerate with
  `python scripts/make_heterogeneity_gif.py`.
- `rdf_visibility.{png,pdf}` — directional 2-D BEV blindspot RDF, per kind/load
  class. The forward-sector curves show the bonnet/load notch and recovery beyond
  `r_max`. Regenerate with `python scripts/make_rdf.py`.
- `benchmark_horizon.{png,pdf}` — ADE/FDE vs horizon for every model.
- `benchmark_agents.{png,pdf}` — ADE/FDE vs agent count `M`.
- `training_curves.{png,pdf}` — diffusion and Trajectron++ loss curves, plus
  Trajectron++ best-of-K validation ADE.
- `planner_comparison.{png,pdf}` — success, cost `J`, intrusion, travel time.
- `lambda_sweep.{png,pdf}` — cost / intrusion / travel time vs `lambda_1`.
- `planner_ablations.{png,pdf}` — mode count, `lambda_blind` and
  `lambda_offroad` ablation with chosen-manoeuvre counts.
- `failure_cases.{png,pdf}` — failure / hard cases for the joint planner.
- `demo_*.{png,pdf,gif}` — Robotarium social-navigation cases.
- `cmot_<id>.gif` and `cmot_<id>_tracks.png` — annotated real-world CMOT clip
  and its image-plane tracks (`scripts/cmot_demo.py`).
- `cmot_<id>_calibration.png` — source frame with the projected BEV grid, road
  polygons, and vehicle rectangles.
- `cmot_<id>_bev.gif` — metric BEV replay of the recorded workers/equipment with
  a fixed-radius robot (`scripts/cmot_bev.py`).

### Baseline encounter demos

The side-by-side encounter GIFs put every planner on the same seed, the same
crowd and the same clock, so the only difference is the robot's policy:

```bash
python scripts/find_situations.py --out figures/baselines/situations.json
python scripts/make_baseline_gifs.py --situation all
```

`find_situations.py` records the time of the peak geometric signature for each
encounter (head-on pedestrian, blind-spot worker, crossing vehicle, dense crowd)
and that frame becomes the still.

Every panel of a baseline GIF runs on its own copy of the same seed, so the site,
the crowd and the clock are identical and the only difference is the robot's
policy. Each panel carries a robot-centred magnifier: the arena is 60 m across,
so at slide size a 0.8 m body is a few pixels and the encounter is invisible
without it. `situations.json` records the time of the peak geometric signature,
and that is the frame used for the still.

### Real-world CMOT demo

`scripts/download_cmot.py` fetches a validation subset of the public
[CMOT dataset](https://github.com/XZ-YAN/CMOT-Dataset) (Yan et al., 2025) from
the authors' Alibaba Cloud share. The share is anonymous; the script reads the
video-preview HLS stream at the highest available template (FHD when offered),
remuxes it with `ffmpeg`, and stores the MOT annotations from GitHub alongside
it under `data/raw/cmot/` (git-ignored). A manifest records the source size,
resolution, template, and SHA-256 for each clip.

`scripts/cmot_demo.py` overlays the annotated workers, materials, and machines
on a clip and plots their image-plane tracks:

```bash
python scripts/download_cmot.py --splits val
python scripts/cmot_demo.py --sequence 0022 --max-seconds 8 --fps 5 --max-width 800
```

The image-plane demo is a quick real-world analogue. The metric BEV pipeline
below converts the same annotations into the construction-site scene. CMOT
supplies bounding boxes in the camera frame, and the 29 fps sequences are
transcoded to 25 fps by the share, so annotations are matched by timestamp. The
dataset is CC BY-NC 4.0 (non-commercial research only).

### CMOT BEV replay

`scripts/cmot_bev.py` converts a sequence with a calibration file into a metric
BEV replay:

```bash
python scripts/cmot_bev.py --sequence 0001 --calibrate-only
python scripts/cmot_bev.py --sequence 0001
```

`configs/cmot/<id>.json` holds four ground points, a provisional world
rectangle, the road/walkable polygons, and the robot centerline. Because the
sites are not surveyed, the metric scale is fitted from vehicle length priors:
the longer image bbox side approximates the vehicle length, and the fit factor
is reported in `replay.json`. Workers are used as a sanity check, and the
calibration overlay should be reviewed before the full render.

`--calibrate-only` writes `figures/cmot_<id>_calibration.png`, which projects
the BEV grid, road polygons, and vehicle rectangles back onto a source frame.
The full run writes:

- `data/processed/cmot/<id>/replay.npz` — positions, headings, speeds, active
  mask, classes, footprints, road/walkable polygons, and the robot path;
- `data/processed/cmot/<id>/replay.json` — calibration, scale fit, and metrics;
- `figures/cmot_<id>_bev.gif` — filled road/walkable area, class-sized vehicle
  rectangles, workers, and a human-sized robot running the fixed-radius planner.

Recorded agents are pinned to their measured poses and do not react to the
robot, so the trial measures avoidance against real-world motion rather than
reciprocal social behavior. Vehicle footprints are priors (mixer 9 x 2.5 m,
PC-truck 12 x 2.5 m, and so on); the fitted scale is approximate.

The replay normalizes the BEV orientation so image-right is +x and image-up is
+y, which removes accidental mirrors from the calibration point order. Vehicle
headings are low-pass filtered over 0.8 s and frozen below 0.2 m/s, so the
rectangles no longer snap between box-noise and route directions. `--extra-seconds`
continues the robot after the clip with every track held at its last observed
pose; the returned `robot_path` is longer than the recorded replay.

For faithful ground geometry, annotate one reference frame per clip with the
self-contained browser tool:

```bash
python scripts/cmot_annotate.py --sequence 0001 --time 5
```

Open `annotations/cmot_0001_annotate.html`, draw the calibration rectangle,
road/walkable polygons, vehicle ground quads, and robot route, then place the
downloaded JSON at `configs/cmot/0001_annotations.json`. Rerun with:

```bash
python scripts/cmot_bev.py --sequence 0001 \
    --annotations configs/cmot/0001_annotations.json
```

The synced source-video + BEV comparison clips used on the project page are
built with:

```bash
python scripts/make_cmot_web.py
```

It writes `docs/static/videos/cmot_<id>_compare.mp4` and poster frames. The
source panel is frozen on its last frame while the robot finishes its route, so
both panels have the same duration.

The annotation protocol and JSON schema are in
[`docs/cmot_annotation.md`](docs/cmot_annotation.md). Annotated ground quads
correct the box center and are checked against the class length/width priors
before rendering; the rectangle orientation follows the smoothed track tangent,
so it stays aligned with the path rather than snapping to the quad.

## Tests

```bash
python -m pytest -m "not slow"   # fast unit/integration tests
python -m pytest -m slow         # end-to-end Robotarium smoke test
```

Coverage includes dynamics integration, scene invariants and scale invariance,
environment determinism and the working/moving state machine, ORCA reciprocity
and clearance, FOV-gated robot avoidance, ADE/FDE/barrier/cost closed forms,
predictor shapes and velocity
estimation, dataset generation and round-trip, the learned predictors (train,
predict, save/load, target-scale round-trip, Gaussian NLL) and the CV prior,
planner goal-reaching and static-obstacle avoidance, the joint planner (valid
commands, oracle goal-reaching, the reactive guard, escape manoeuvres,
safety-in-reverse-diffusion projection) and the trial harness, manoeuvre-
stratified diagnostics, Robotarium
coordinate mapping and demo seed ranking, and the Robotarium collision/boundary
validation. Tests that need PyTorch skip cleanly without it.

## Layout

```
construction_nav/
  config.py         layout + physical constants (scale-invariant via Layout)
  entities.py       Node, Highway, Agent, Robot, Scene
  graph.py          mesh construction, routing, polyline geometry
  dynamics.py       unicycle / bicycle integrators
  orca.py           ORCA half-planes and the 2-D velocity solver
  env.py            generate_scene + ConstructionEnv (closed loop)
  map.py            road/off-road geometry, margin, and local map patches
  metrics.py        ADE / FDE / barriers / cost J
  evaluate.py       open-loop predictor evaluation (ADE/FDE vs H, M; stratified)
  trials.py         randomized-trial planner evaluation (cost J, ablations)
  render.py         static scene rendering
  render_anim.py    rollout animation (GIF / MP4)
  render_trials.py  trajectory plots and metric charts
  render_metrics.py benchmark / planner charts and training curves
  render_predictions.py  MotionDiffuser-style schematics
  perception.py     direction-dependent 2-D BEV visibility / blindspot RDF
  data/             rollout dataset generation + torch Dataset wrappers
  predict/          predictor interface, constant velocity, diffusion, Trajectron++
  planner/          planner interface, fixed-radius baseline, joint planner
  robotarium/       arena mapping, bridge, demos
  cli.py            `python -m construction_nav ...`
scripts/            train / benchmark / planner-eval / stratified-eval / figure / demo
tests/              pytest suite
checkpoints/        trained model weights (git-ignored)
```

## Roadmap

Implementation is complete across the three vertical slices. Natural next steps:

- Full-scale MotionDiffuser (per-agent transformers, latent maps) and the optional
  speculative-decoding experiment.
- A CMOT->BEV map encoder so the robot reasons over the raw worksite image.
- Trajectron++'s graph attention and depthwise encoders for a faithful baseline.
- On-hardware Robotarium deployment (the bridge already runs the same loop).

## Notes and limitations

- `D_S` is a collision radius and `D_C` a safety radius; the barrier terms use
  squared distances per Eq. (2). ORCA uses `max(D_S_i, D_S_j)` as the pair's
  combined radius, which equals Eq. (2)'s `D_S` for human–robot pairs and is
  conservative (keeps the vehicle's larger radius) for vehicles.
- High-risk zones are represented explicitly as the off-road complement of the
  road union (`map.py`), and Eq. (3) now includes an off-road deficit term. The
  hazard hatch is only the rendering of the same geometry. The learned
  predictors receive a local road/off-road patch; the planner scores its own
  candidate paths against the map.
- Only the robot is penalised for leaving the road. Agents still follow their
  graph routes without an off-road controller term, so the proposal's "all
  agents navigate around high-risk zones" remains a documented deviation.
- Agent counts run 5–19 non-robot agents (6–20 entities). At the top of that
  range the peripheral ring is densely packed, so workstation separations relax
  and the spawn clearances become soft (never below `D_S`).
- The 0.5 s timestep is coarse relative to agent speed, and slow vehicles turn
  sluggishly (a 1 m/s bicycle with a 2.5 m wheelbase has a 4.3 m minimum turning
  radius). ORCA's 0.35 m margin absorbs the step at the reference scale; brief
  agent–agent touching or overlap is still possible, especially at `M = 19`.
  Because agent motion is now pure ORCA (no social-force or positional
  correction), these overlaps are reported by `n_agent_overlap_steps`,
  `n_agent_overlap_events`, and `max_agent_penetration` rather than removed.
- ORCA is solved in velocity space and then projected onto the unicycle/bicycle
  kinematics, so its guarantee holds for the commanded velocity, not exactly for
  the integrated pose; the reachable-velocity scaling keeps the gap small.
- The Robotarium demo is a schematic at hardware scale; its collision notion is
  the GRITSbot body, which is larger than the scaled agents, so the site-frame
  metrics (Eq. 2/3) are the authoritative safety measures.
- Full-scale MotionDiffuser replication (and the optional speculative-decoding
  experiment) is out of scope; the diffusion model is
  deliberately small and CPU-trainable.
- The visibility profile is sampled per agent and given to the predictors as an
  **oracle** input. Attentiveness is not observable by a real robot; the
  deployable variants are visible-only (carrying/geometry) or an inferred
  attentiveness estimate from behaviour. Human yielding is softened by the same
  visibility field, so a distracted carrier may take almost none of the ORCA
  recovery.
- Blindspot profiles are direction-dependent and randomized within each kind;
  the RDF figure aggregates thousands of ego frames. A single frame has only
  `M` neighbour points, so per-frame RDFs are not meaningful.
- Constant velocity is still a reasonable short-horizon baseline, but per-agent
  cruise speeds, acceleration limits and the time-varying pace break the
  constant-velocity assumption: CV's `H=1` error is no longer zero, and ORCA
  plans only against instantaneous velocities. The learned models are most
  useful at longer horizons and for the multimodal interaction cases the planner
  consumes.
- The reduced Trajectron++ is a like-for-like multimodal baseline, not a faithful
  reproduction of the published architecture (no graph attention or depthwise
  encoders).
- The joint planner's hard-constraint test is evaluated against the *predicted*
  modes (an expected-value `h_S >= 0`), with the reactive clearance guard covering
  the true state; a safety filter over measured state (a true control barrier
  function) would harden this further.
- On the planner test set the joint planner never outright failed (timeout or
  sustained collision), so `figures/failure_cases.png` shows the **hardest** cases
  -- the trials with the largest intrusion, where an agent cut across the robot's
  route -- rather than catastrophic failures. Safety-diffusion conditioning
  changed little on these sites because the manoeuvre filter already dominates;
  it is most useful in denser scenes where the nominal plan itself is unsafe.
