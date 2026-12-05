# Content revision spec — `docs/index.html`

Scope: four gaps only (related-work positioning, a discussion paragraph on the ORCA ranking, captions/alt text for three visuals, one Method paragraph). This file is a spec, not an edit. Nothing here has been applied.

Rules for whoever applies it:

- Edit `docs/index.html` only. No changes to `docs/static/css/**`, so every block below uses classes the page already styles (`section`, `container is-max-desktop content`, `table-container`, `table is-fullwidth is-size-7`, `columns is-centered`, `column is-full`, `subtitle has-text-centered`, `is-size-7 has-text-grey`). The only inline style used is `width:100%` on the new video, matching the page's existing use of inline `style` attributes.
- Do not touch the nine-planner table, the predictor table, or any number already on the page. The four new passages introduce only the numbers listed in "Verified numbers" below, each tied to a key.
- American spelling in all new text (`normalized`, `standardized`, `neighbors`, `maneuver`), even where nearby page text uses British forms.
- Third person plural / project voice, no marketing adjectives, no em-dashes in new sentences.

Source of every fact used: `figures/planner_eval.json`, `figures/robotarium_methods.json`, `figures/benchmark.json`, `construction_nav/config.py`, `construction_nav/env.py`, `construction_nav/perception.py`, `construction_nav/planner/orca.py`, `construction_nav/planner/joint.py`, `construction_nav/predict/diffusion.py`, `construction_nav/predict/trajectron.py`, and the checkpoint metadata in `checkpoints/diffusion.pt` / `checkpoints/trajectron.pt`.

---

## Block A — Related work (new section)

**Target section:** new `section`, inserted between `Environment` and `Method`.
**Action:** INSERT BEFORE `<!-- Method -->` (i.e. after the `Environment` section's closing `</div></section>`, before the `<!-- Method -->` comment at line 327).

**Recommendation and why.** Put related work immediately before `Method`, not after the `Abstract`. Three reasons. (1) The Environment section ends by defining the visibility field `V(r, θ)` and the crowd's ORCA policy, which is exactly the vocabulary the table's two discriminating columns need; a reader arriving from the Abstract does not yet know what "operator blindspot" means in this project. (2) The table's job is to justify the choice of three implementations plus a hardware transfer, and that choice is what the next section presents; adjacent placement makes it an argument rather than a survey. (3) On a project page the Abstract is the skimmable result summary, and inserting a 4x5 table between it and "The problem" breaks the problem to environment to method narrative before the reader has a reason to care about the comparison.

**Section class.** Use `class="section"`. This leaves two white sections adjacent (this one and `Method`), which the page already does elsewhere (`Real-world CMOT replays` then `Reproducing it`). If strict alternation is wanted, add `hero is-light` to this section and remove it from `Method`; that is a one-line change on `Method` and no other section needs to move.

Paste:

```html
    <!-- Related work -->
    <section class="section">
      <div class="container is-max-desktop content">
        <h2 class="title is-3">Related work</h2>
        <p>Reciprocal collision avoidance computes a collision-free velocity for each agent from half-planes built against its neighbors, splitting the recovery between the pair (van den Berg et al., 2011). ORCA needs only current positions and velocities. It carries no forecast, no model of an agent beyond a disc of a given radius, and no map term. The same solver is cheap and is implemented on many mobile-robot platforms, which is why it is the policy every worker and vehicle already runs in this environment and the baseline the robot is measured against. What it cannot express is the asymmetry that defines a site: an agent that does not yield to the robot, a blind sector that hides the robot from an agent until it is already close, or a corridor boundary the robot should not cross.</p>
        <p>Learned prediction supplies what ORCA lacks. Trajectron++ conditions a recurrent encoder on heterogeneous node types, an agent-centric map and a discrete latent over interaction modes, so it is type-aware, map-aware and multimodal (Salzmann et al., 2020, ECCV). MotionDiffuser denoises the futures of all agents in one joint sample and supports guided or constrained sampling at inference time (Jiang et al., 2023, CVPR). Both are evaluated open loop on road-traffic datasets, and neither has a term for what an operator can see. This project keeps the joint diffusion formulation and adds the two terms a worksite needs: a blind/seen cost that prices how visible the robot is to each agent, and an off-road corridor cost. It also encodes the worksite asymmetry in the crowd's own policy, where a vehicle takes 20% of the recovery against a worker but is excluded from the robot's constraint set entirely, and reports closed-loop transfer of the same stack to Robotarium hardware.</p>

        <div class="table-container">
          <table class="table is-fullwidth is-size-7">
            <thead>
              <tr>
                <th>Method</th>
                <th>Heterogeneous dynamics</th>
                <th>Multimodal prediction</th>
                <th>Map / constraint awareness</th>
                <th>Operator blindspots</th>
                <th>Physical robot transfer</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>ORCA (van den Berg et al., 2011)</td>
                <td>No (disc agents, speed cap)</td>
                <td>No</td>
                <td>No</td>
                <td>No</td>
                <td>Yes (many platforms)</td>
              </tr>
              <tr>
                <td>Trajectron++ (Salzmann et al., 2020)</td>
                <td>Yes (node types)</td>
                <td>Yes (CVAE latent, <em>K</em> modes)</td>
                <td>Yes (agent-centric map)</td>
                <td>No</td>
                <td>No (dataset benchmarks)</td>
              </tr>
              <tr>
                <td>MotionDiffuser (Jiang et al., 2023)</td>
                <td>No (one model for all agents)</td>
                <td>Yes (joint, guided sampling)</td>
                <td>Yes (scene and map context)</td>
                <td>No</td>
                <td>No (open-loop benchmarks)</td>
              </tr>
              <tr>
                <td>This work</td>
                <td>Yes (unicycle, bicycle, stationary peers)</td>
                <td>Yes (diffusion <code>K = 6</code>, Trajectron++ <code>K = 20</code>)</td>
                <td>Yes (road patch and off-road cost)</td>
                <td>Yes (blind/seen cost)</td>
                <td>Yes (Robotarium, three runs)</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p class="is-size-7 has-text-grey">Capability marks describe the method as published. <em>Yes</em> means the capability is part of the method, not of the experiment reported here; the last row describes what this repository implements and reports.</p>
      </div>
    </section>
```

**Trace (not for the page).**

- Trajectron++ as type-aware, map-aware and multimodal: `construction_nav/predict/trajectron.py` docstring ("recurrent history encoder, a discrete latent ... decoder that emits a future trajectory per mode", "no graph attention, no depthwise encoders"), `decode_all_modes` at line 124, `prior_head` at line 72. The reduced model keeps node kind/state embeddings (`EntityEncoder`), which is why the table says "node types" and not the full published architecture.
- ORCA as forecast-free, map-free, disc-based: `construction_nav/planner/orca.py` lines 1-8 and 55-70; no visibility term anywhere in the file.
- MotionDiffuser as joint + guided sampling: `construction_nav/predict/diffusion.py`, `ddim_sample_conditioned` docstring and `project_robot_safety` ("classifier-style guidance inside reverse diffusion").
- The 20% / excluded asymmetry: `construction_nav/config.py:103` (`ORCA_RESPONSIBILITY = {"human": 1.0, "vehicle": 1.0/4.0}`) gives 20% against a human in agent-agent pairs; `construction_nav/env.py:1143-1146` states that vehicles never avoid the robot, and the human-only robot term sits at `env.py:1185-1197`. The two statements are different scopes and the sentence in Block A keeps both.
- `K = 6` / `K = 20`: `checkpoints/diffusion.pt` meta `n_samples = 6`; `checkpoints/trajectron.pt` meta `n_modes = 20`.

---

## Block B — Why the reactive rows score best

**Target section:** `Results`.
**Action:** INSERT AFTER the planner-legend `<div class="box">` (the box whose last line is `<p><strong>MPC + perfect:</strong> optimises route progress and clearance with ground-truth futures.</p>`, line 511), before the section's closing `</div>`.

**Recommendation and why.** Put this at the end of `Results`, not at the start of `Limitations`. It is an interpretation of the table directly above it, so it belongs where the reader still has the table in view; `Limitations` is a list of scope limits on the system and the validation (miniature arena, kinematic vehicles, oracle visibility), and a benchmark-reading caveat dropped in there reads as a defect of the method rather than a property of the comparison. Ending `Results` on the caveat also sets up the `Limitations` section instead of competing with it.

Paste:

```html
        <p><strong>Reading the ranking.</strong> ORCA and ORCA with constant-velocity forecasting hold the two lowest costs among the baselines (<code>J</code> 92.78 and 94.05) and, outside the fixed-radius row, the lowest contact counts (3 and 2 events, each lasting a single 0.5 s step). Three properties of the benchmark explain this, and none of them is evidence that reciprocal avoidance plans better. First, the crowd is ORCA: the baseline shares the agents' solver, their responsibility split and their 0.35 m step margin (<code>ORCA_RESPONSIBILITY</code> and <code>ORCA_SAFETY_MARGIN_REF</code> in <code>config.py</code>), so the robot issues the commands its neighbors' model already expects, while every other row asks the crowd to absorb a policy it was not written against. Second, ORCA searches velocity space continuously once per step, whereas the MPC rows choose from a discrete menu of four speed scales by three heading offsets (<code>planner/joint.py</code>), so a detour or a slowdown has to be spelled as one of twelve route-following maneuvers. Prediction error does not account for the gap: MPC with perfect forecasts scores 107.94 against 105.18 for joint diffusion with safety sampling, so the action set costs more than the difference between a perfect and a learned forecast. Third, ORCA has no map term and no blind-sector term, so nothing in its objective prices visibility. Its blind time is in fact higher than either diffusion row (4.67 s against 2.88 s with safety sampling) and it still scores lower, because the column that separates the rows is travel (85.5 s against 95.2 s). ORCA wins on the two axes it does not model because it never spends travel time buying them. The point estimates order the rows, but the bootstrap intervals overlap (ORCA 89.72 to 95.93 against 95.90 to 116.69 for diffusion with safety), so this is a ranking of point estimates on one benchmark, not a separated margin.</p>
```

**Trace (not for the page).** All from `figures/planner_eval.json` (`M = 7`, 32 trials, seeds 100-131):

| Claim | Key |
|---|---|
| `J` 92.78 / 94.05 | `planners["ORCA"].mean_J`, `planners["ORCA + Constant Velocity forecasting"].mean_J` |
| contacts 3 / 2, steps 3 / 2 | same rows, `n_collision_events`, `n_collision_steps` |
| fixed-radius row has 1 event | `planners["fixed-radius avoidance + perfect trajectory forecasting"].n_collision_events` |
| CIs | `...["ORCA"].ci.J` = [89.72, 95.93]; `...["joint planner (diffusion + safety diffusion)"].ci.J` = [95.90, 116.69] |
| 107.94 vs 105.18 | `planners["MPC + perfect trajectory forecasting"].mean_J`, `planners["joint planner (diffusion + safety diffusion)"].mean_J` |
| blind 4.67 / 2.88, travel 85.5 / 95.2 | `mean_blindspot_time`, `mean_travel_time` on the ORCA and diffusion+safety rows |
| four scales by three offsets, twelve maneuvers | `construction_nav/planner/joint.py:72-73` (`(1.0, 0.6, 0.3, 0.0)` x `(-25, 0, 25)` deg), enumerated at lines 202-203; the four turn-in-place escape headings at line 252 are outside the twelve |
| shared solver, split, 0.35 m margin | `construction_nav/planner/orca.py:1-8`, `:60`; `config.py:103`, `:107` |

---

## Block C1 — Visibility figure (Environment)

**Target section:** `Environment`.
**Action:** INSERT AFTER the section's third paragraph (the one ending "...the predictor receives the sampled oracle profile for this first pass.</p>", line 323).

Asset already present: `docs/static/images/visibility_sectors.png` (three panels titled *Human (unloaded)*, *Human + Load*, *Vehicle*; axes *Relative Angle θ* -180 to 180 deg and *Range r (m)* 0 to 9; green / grey / red with an in-figure legend). No new CSS: reuse the single-image pattern already used by `stratified_eval.png`.

Paste:

```html
        <div class="columns is-centered">
          <div class="column is-full">
            <img src="static/images/visibility_sectors.png" alt="Three panels of visibility state against relative angle and range: an unloaded worker, a worker carrying a load, and a site vehicle. Green marks the forward field of view, red the rear blind sector and the front occluder, and grey the peripheral region." loading="lazy">
            <h2 class="subtitle has-text-centered">
              Visibility state at the 60 m reference scale, from <code>perception.py</code> with <code>Layout.for_arena(60.0)</code> and the deterministic <code>default_profile</code>. An unloaded worker sees to 4.5 m within 60&deg; of the heading and is blind within 40&deg; of straight back (3.6 m). A worker carrying a load sees to 4.0 m within 52.5&deg;, is blind within 60&deg; of straight back (4.4 m), and carries an occluder 30&deg; either side of the heading from 0.25 to 2.4 m ahead. A vehicle sees to 7.5 m within 60&deg;, is blind within 80&deg; of straight back (5.0 m), and has a bonnet occluder 30&deg; either side from 1.0 to 2.4 m ahead. Trials draw these parameters from <code>sample_profile</code>, so each panel is one reference profile, not a sample.
            </h2>
          </div>
        </div>
```

**Trace (not for the page).** `construction_nav/perception.py:342` (`visibility_state_array`) and `:252` (`default_profile(kind, layout, carrying=False)`); `construction_nav/config.py:237` (`Layout.for_arena`). Values from the `_BASE` and `_FOV` tables via `default_profile` at 60 m: human `fov_half_angle` 60.0 deg, `fov_range` 4.50 m, `blind_half_angle` 40.0 deg, `blind_range` 3.60 m; loaded human 52.5 deg / 4.00 m / 60.0 deg / 4.40 m, occluder `half_angle` 30 deg, `r_min` 0.25 m, `r_max` 2.45 m; vehicle 60.0 deg / 7.50 m / 80.0 deg / 5.00 m, occluder 30 deg, `r_min` 1.00 m, `r_max` 2.40 m. The caption rounds 2.45 to 2.4 and 2.40 to 2.4; both come from `body_radius + 2.2*k` and `body_radius + 1.4*k`.

**Figure fixes for the coder (not caption text).** Three defects in the shipped PNG: (a) the front-occluder band is drawn from r = 0 rather than from `BlindSector.r_min` (0.25 m for a loaded worker, 1.0 m for a vehicle), which overstates the occluded range; (b) the occluder label is dark red on green in the *Human + Load* panel and white on green in the *Vehicle* panel, so contrast and colour coding are inconsistent between panels; (c) the y axis runs to 9 m, which exists to clear the vehicle's 7.5 m view but leaves a mostly empty band in the two worker panels. (c) is cosmetic and can be left; (a) and (b) are worth redrawing.

---

## Block C2 — Reproduced pipeline diagram

**Target section:** the unlabeled figure carousel (`<!-- Results carousel -->`, lines 208-306), the third `<div class="item">` — the one currently showing `static/images/pipeline.png` (lines 225-230).
**Action:** REPLACE that whole `<div class="item">` block.

Asset already present: `docs/static/images/pipeline_joint.png` (four labelled stages, left to right: *1. Scene Inputs*, *2. Shared Encoder*, *3. Multimodal Predictors*, *4. MPC Planner*; the predictor stage is split into *Conditional Diffusion (K = 6 joint Rollouts)* and *Reduced Trajectron++ (K = 20 Discrete Modes)*).

Paste:

```html
            <div class="item">
              <img src="static/images/pipeline_joint.png" alt="Four-stage pipeline. Scene inputs (agent histories, an ego-centric road patch, and visibility features) feed a shared Transformer mixer, which feeds a conditional diffusion head with K = 6 joint rollouts and a reduced Trajectron++ head with K = 20 modes; both drive a receding-horizon MPC." loading="lazy">
              <h2 class="subtitle has-text-centered">
                The stack in four stages. Stage 1 collects the histories of <code>N = M + 1</code> entities with kind and state, an ego-centric road / off-road patch, and each agent's visibility features. Stage 2 encodes them once in a shared Transformer mixer. Stage 3 reads that context two ways: conditional diffusion returns <code>K = 6</code> joint rollouts through 10-step DDIM from a constant-velocity prior, with the robot row inpainted and projected out of every agent's <code>D_S</code> disc inside reverse diffusion; the reduced Trajectron++ decodes <code>K = 20</code> modes per entity from the same context in a single pass and weights them with its prior head. Stage 4 runs the receding-horizon MPC over route-following maneuvers, scores them on the time-budget cost, and filters the chosen command through a reactive clearance guard.
              </h2>
            </div>
```

**Trace (not for the page).** `checkpoints/diffusion.pt` meta: `horizon` 16, `diffusion_steps` 100, `n_samples` 6, `sample_steps` 10; `checkpoints/trajectron.pt` meta: `horizon` 16, `n_modes` 20. `construction_nav/predict/diffusion.py:171-249` (`ddim_sample_conditioned`: robot row pinned to `robot_plan`, `project_robot_safety` applied every reverse step), `:145-165` (projection out of each agent's `D_S + margin` disc). `construction_nav/predict/trajectron.py:124-134` (`decode_all_modes`: per-entity K modes plus prior probabilities). `construction_nav/planner/joint.py:1-28` for the four planner stages.

**Diagram text that the coder should fix while redrawing.** (a) The diffusion box reads "CV Prior + 6 Noise Seeds / Determines base + 6 Gaussian x_T", which implies seven trajectories; there are `K = 6` samples, each a Gaussian draw denoised on top of the constant-velocity prior. (b) The MPC score box lists "`D_S` / `D_C` safety + blindspot + road map + goal progress" and omits freeze time, so it does not match the five-term cost the page describes. (c) The Trajectron box correctly says "decodes 20 weighted modes per agent independently"; keep that wording, it is the one sentence the new caption depends on.

---

## Block C3 — Robotarium comparison video

**Target section:** `On the Robotarium`.
**Action:** INSERT AFTER the three-planner carousel (the `<div class="carousel results-carousel">` holding `demo_social_navigation_oracle.gif`, `..._diffusion.gif`, `..._trajectron.gif`, closing at line 636), still inside the second `container`.

Assets already present: `docs/static/videos/robotarium_hardware_compare.mp4` (1920x540, 25 fps, 377 frames, 15.08 s, two panels with title bars reading *Trajectron++ (8x)* and *Diffusion + Safety (8x)*) and `docs/static/images/robotarium_compare_poster.jpg`.

Paste:

```html
          <h3 class="title is-5 has-text-centered" style="margin-top:1.5rem">
            Same scene on hardware (seed 15)
          </h3>
          <div class="columns is-centered">
            <div class="column is-full">
              <video controls muted loop playsinline preload="metadata" style="width:100%"
                     poster="static/images/robotarium_compare_poster.jpg"
                     aria-label="Side-by-side Robotarium footage from an overhead camera: Trajectron++ on the left and diffusion with safety sampling on the right, each driving a miniature robot between two goals at eight times real time.">
                <source src="static/videos/robotarium_hardware_compare.mp4" type="video/mp4">
                Your browser does not support the video tag.
              </video>
              <h2 class="subtitle has-text-centered">
                Trajectron++ (left) and diffusion with safety sampling (right) on the Robotarium, seed 15, at 8&times; speed. Both panels begin at the first synced control step, so initialization is trimmed. Platform clocks run 116.6 s for diffusion and 125.2 s for Trajectron++, so a 15 s clip at this rate covers about 121 s and the last 4.6 s of the Trajectron++ panel fall outside it. Both runs reach both goals with zero <code>robots_too_close</code>, zero out-of-boundary and zero actuator-limit violations.
              </h2>
            </div>
          </div>
```

**Trace (not for the page).** `figures/robotarium_methods.json`: `diffusion.robotarium.t` 116.62, `trajectron.robotarium.t` 125.24, and `validation.robots_too_close` / `robots_outside_boundaries` / `exceeded_actuator_limits` all 0 on both. Trimmed initialization and the two clocks are the same claims the `On the Robotarium` prose already makes. Duration from `ffprobe`: 15.08 s, 377 frames at 25 fps.

**Preferred alternative (if the coder is re-encoding).** 8x of the longer run is 125.2 / 8 = 15.65 s, so ship 16 s and replace the last two sentences of the caption with:

```html
                Trajectron++ (left) and diffusion with safety sampling (right) on the Robotarium, seed 15, at 8&times; speed. Both panels begin at the first synced control step, so initialization is trimmed, and both are shown to their final step; the platform clocks run 116.6 s and 125.2 s. Both runs reach both goals with zero <code>robots_too_close</code>, zero out-of-boundary and zero actuator-limit violations.
```

---

## Block D — Method, first paragraph

**Target section:** `Method`.
**Action:** REPLACE the first `<p>` of the section (line 331, the paragraph beginning "All predictors share a scale-free representation..." and ending "...Training uses a warm-up + cosine schedule and early stopping.</p>"). Leave the second paragraph and the three boxes untouched.

Paste:

```html
        <p>All predictors share a scale-free representation where entity positions are normalized by arena size, consuming shared observations over <code>N = M + 1</code> entities and returning forecasts over horizon <em>H</em>. Three predictors implement this interface: constant velocity; a reduced Trajectron++ using a discrete latent, a bivariate-Gaussian decoder and 20 modes, trained on its deployed prior mixture by exact marginal likelihood; and a compact MotionDiffuser-style diffusion model combining a GRU history encoder with a self-attention transformer block across entity tokens. Both learned predictors encode an ego-centric local road/off-road patch, so the forecast conditions on corridor geometry rather than on histories alone. The two learned models differ in what one sample is. The diffusion model denoises a single joint tensor over all <code>N</code> entities, so a draw is one consistent future for the robot and its neighbors; the reduced Trajectron++ shares the same encoded context across entities but decodes each entity's 20 modes independently and weights them with its own prior head, so its output is a set of per-entity marginals rather than a joint draw. That difference decides which model can carry the safety mechanism: with a joint draw the robot row can be pinned by inpainting and projected out of every agent's <code>D_S</code> disc at every horizon step inside reverse diffusion, and the remaining rows then respond to that plan, whereas per-entity marginals give nothing to pin and the robot's intended future never enters the neighbors' decode. On a CPU budget the diffusion model uses <code>x0</code>-prediction rather than noise prediction, a cosine noise schedule ensuring terminal noise purity, and residual diffusion over a constant-velocity prior, with <code>K = 6</code> samples and 10 DDIM steps; the residual and Trajectron displacements are standardized to unit variance. Training uses a warm-up + cosine schedule and early stopping.</p>
```

**Trace (not for the page).** Joint tensor over `N` rows: `construction_nav/predict/diffusion.py`, `ddim_sample_conditioned` (`x = torch.randn(n_samples, n, horizon * 2)`, robot row `n - 1` pinned). Per-entity decode: `construction_nav/predict/trajectron.py:118-134` (decoder input is `concat(ctx, one-hot z)` per entity) and `TrajectronPredictor.predict` (returns `(M, K, H, 2)` samples with `(M, K)` prior weights). Note the trajectory model's own docstring calls the encoder joint over `N = M + 1`; the paragraph says exactly that and locates the difference at decode, not at the encoder. `K = 6` / 10 DDIM steps / `x0`-prediction / cosine schedule: `checkpoints/diffusion.pt` meta and `diffusion.py:92-124`.

---

## Verified numbers (do not re-derive; each is a key)

`figures/planner_eval.json` (`num_agents` 7, `trials` 32, `seed_start` 100):

| planner key | mean_J | ci.J | n_collision_events | n_collision_steps | mean_travel_time | mean_blindspot_time |
|---|---|---|---|---|---|---|
| `ORCA` | 92.78 | [89.72, 95.93] | 3 | 3 | 85.5 | 4.67 |
| `ORCA + Constant Velocity forecasting` | 94.05 | [90.66, 97.96] | 2 | 2 | 86.5 | 4.73 |
| `fixed-radius avoidance + perfect trajectory forecasting` | 103.42 | [96.82, 110.14] | 1 | 1 | 93.4 | 6.80 |
| `MPC + perfect trajectory forecasting` | 107.94 | [96.89, 121.61] | 8 | 206 | 96.6 | 2.80 |
| `joint planner (diffusion)` | 106.24 | [95.98, 118.78] | 7 | 158 | 95.4 | 3.33 |
| `joint planner (diffusion + safety diffusion)` | 105.18 | [95.90, 116.69] | 7 | 157 | 95.2 | 2.88 |
| `joint planner (constant velocity)` | 110.10 | [98.23, 124.16] | 12 | 304 | 97.5 | 2.78 |
| `joint planner (trajectron++ (reduced))` | 111.76 | [98.52, 128.45] | 11 | 215 | 97.9 | 3.34 |

`figures/robotarium_methods.json` (seed 15): `oracle.site.J` 246.28, `oracle.site.travel_time` 161.5, `oracle.robotarium.t` 123.32; `diffusion.site.J` 272.63, `travel_time` 168.5, `robotarium.t` 116.62; `trajectron.site.J` 353.68, `travel_time` 164.0, `n_collision_events` 2, `robotarium.t` 125.24. All `validation.*` counters 0.

`figures/benchmark.json`: at `horizons["16"]`, diffusion ADE is 32.8 / 34.7 / 32.6% below constant velocity at `agents` 5 / 7 / 9. The page's existing "about 33-35%" sentence stays as written; no new text repeats an ADE figure.

---

## Sections this spec expects to change in `docs/index.html`

1. New `Related work` section, inserted before `<!-- Method -->` (after `Environment`) — INSERT BEFORE.
2. `Environment` — INSERT AFTER third paragraph: visibility figure and caption.
3. Unlabeled figure carousel (`<!-- Results carousel -->`), third item — REPLACE `static/images/pipeline.png` item with `static/images/pipeline_joint.png` and new caption.
4. `Results` — INSERT AFTER the planner-legend `div.box`: "Reading the ranking" paragraph.
5. `On the Robotarium` — INSERT AFTER the three-planner carousel: hardware comparison video and caption.
6. `Method` — REPLACE the first `<p>` only.

Untouched: `Abstract`, `The problem`, `Predictor benchmark`, `Real-world CMOT replays`, `Reproducing it`, `Limitations`, `BibTeX`, both tables, the nine planner boxes, all `docs/static/css/**`.
