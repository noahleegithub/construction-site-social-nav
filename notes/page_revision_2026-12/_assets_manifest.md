# Web asset manifest

Four new assets for `docs/index.html`. Nothing here is referenced by the page yet; apply the
proposed markup in a later pass. All relative paths are given as the page uses them, i.e. resolved
from `docs/`, and all four currently exist on disk.

## 1. `static/images/visibility_sectors.png`

- **Dimensions:** 1360 x 586 px (3 panels, native render; 1.5-1.9x the 700-900 px figure width)
- **Duration:** n/a
- **Size:** 73,367 bytes (72 KB), limit 300 KB
- **Placement:** Section "Environment", directly after the agent-model paragraph (the one that fixes
  `D_S`/`D_C`, the 60 deg half-angle field of view and the rear blindspot cone) and before
  "Method". It summarises the sensing model that paragraph describes in words.
- **Alt text:** `Visibility and blindspot sectors by agent type: range versus relative angle for an
  unloaded human, a human carrying a front load, and a vehicle, with green forward fields of view
  around 4-7.5 m, grey peripheral/out-of-range regions out to 9 m, and red rear blind sectors`;
- **Proposed markup:**
  ```html
  <img src="static/images/visibility_sectors.png" width="1360" height="586"
       alt="Visibility and blindspot sectors by agent type: range versus relative angle for an unloaded human, a human carrying a front load, and a vehicle, with green forward fields of view around 4-7.5 m, grey peripheral/out-of-range regions out to 9 m, and red rear blind sectors">
  ```

## 2. `static/images/pipeline_joint.png`

- **Dimensions:** 2000 x 684 px (downscaled from 2918 x 998)
- **Duration:** n/a
- **Size:** 362,376 bytes (354 KB), limit 400 KB
- **Placement:** Section "Method", as the stage overview at the top of the section (before the
  Constant velocity / Reduced Trajectron++ / diffusion subsections). It supersedes
  `static/images/pipeline.png` as the pipeline figure; keep the old file in place, only swap the
  `src` in a later edit.
- **Alt text:** `Four-stage pipeline: scene inputs (agent histories, local road map, visibility/FOV)
  feed a shared transformer encoder; a multimodal predictor stage runs reduced Trajectron++ with 20
  discrete modes and a conditional diffusion head with 6 joint rollouts; a receding-horizon MPC
  scores candidate manoeuvres with safety, blindspot, road-map and goal terms and executes the
  first step`;
- **Proposed markup:**
  ```html
  <img src="static/images/pipeline_joint.png" width="2000" height="684"
       alt="Four-stage pipeline: scene inputs (agent histories, local road map, visibility/FOV) feed a shared transformer encoder; a multimodal predictor stage runs reduced Trajectron++ with 20 discrete modes and a conditional diffusion head with 6 joint rollouts; a receding-horizon MPC scores candidate manoeuvres with safety, blindspot, road-map and goal terms and executes the first step">
  ```

## 3. `static/videos/robotarium_hardware_compare.mp4`

- **Dimensions:** 1920 x 540 px (two 960-wide arena views side by side, 3.55:1)
- **Duration:** 15.08 s at 8x playback, 377 frames, 25 fps
- **Size:** 1,456,739 bytes (1.39 MB); source side-by-side was 2.51 MB
- **Codec:** H.264 High, yuv420p, CRF 25 preset slow, `+faststart` (moov before mdat)
- **Placement:** Section "On the Robotarium", immediately below the existing Robotarium figure
  block, as the hardware comparison: same arena, same itinerary, Trajectron++ on the left and
  diffusion + safety on the right. The burned-in labels identify the two panels, so no external
  caption is required, but a one-line caption naming the two planners is good.
- **Proposed markup:**
  ```html
  <video controls muted loop playsinline preload="metadata"
         poster="static/images/robotarium_compare_poster.jpg"
         aria-label="Side-by-side Robotarium trial at 8x speed: Trajectron++ planner on the left and diffusion with safety guidance on the right">
    <source src="static/videos/robotarium_hardware_compare.mp4" type="video/mp4">
    Your browser does not support the video tag.
  </video>
  ```

## 4. `static/images/robotarium_compare_poster.jpg`

- **Dimensions:** 1920 x 540 px
- **Duration:** n/a (single frame from t = 9.0 s of the comparison video)
- **Size:** 87,430 bytes (85 KB), JPEG quality 85, 4:2:0, progressive
- **Placement:** Poster attribute of the video above; not displayed on its own.
- **Alt text:** used via the video `aria-label`; if it is ever shown standalone:
  `Mid-run Robotarium frame at 9 s: robots dispersed across the arena in both the Trajectron++
  (left) and diffusion + safety (right) panels`;
- **Proposed markup:** see the `poster` attribute in entry 3.

## Sizes at a glance

| File | Type | Dimensions | Duration | Bytes |
| --- | --- | --- | --- | --- |
| `static/images/visibility_sectors.png` | PNG | 1360 x 586 | - | 73,367 |
| `static/images/pipeline_joint.png` | PNG | 2000 x 684 | - | 362,376 |
| `static/images/robotarium_compare_poster.jpg` | JPEG q85 | 1920 x 540 | - | 87,430 |
| `static/videos/robotarium_hardware_compare.mp4` | H.264 | 1920 x 540 | 15.08 s | 1,456,739 |
