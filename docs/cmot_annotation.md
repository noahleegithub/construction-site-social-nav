# CMOT BEV annotation guide

The current CMOT replay uses axis-aligned MOT boxes, a four-point homography,
and a heuristic scale. That is enough for a rough demo, but not for faithful
ground geometry. To reconstruct the road and vehicle motion accurately, annotate
the **ground plane** on one clean reference frame per video.

## What to annotate

Use `scripts/cmot_annotate.py` to generate a self-contained browser page:

```bash
python scripts/cmot_annotate.py --sequence 0001 --time 5
python scripts/cmot_annotate.py --sequence 0059 --time 5
python scripts/cmot_annotate.py --sequence 0061 --time 5
```

Open `annotations/cmot_<id>_annotate.html` in a browser. It embeds the frame and
works offline. Download the JSON when finished and place it at
`configs/cmot/<id>_annotations.json`.

Annotate these layers, in this order:

### 1. Calibration rectangle

Click four ground points that form a rectangle in the real world, in this order:

1. top-left
2. top-right
3. bottom-right
4. bottom-left

Choose a large, clearly visible ground rectangle: a road segment between two
cross-sections, a gate apron, or a parking bay. Bigger is better; avoid marking
points on vehicles, material stacks, or raised kerbs.

Enter the rectangle's real width and height in metres. If you do not have site
dimensions, use a vehicle as a ruler:

- A mixer is about **9 m long x 2.5 m wide**.
- A PC-truck is about **12 m long x 2.5 m wide**.
- A worker is about **1.7 m tall**.

For example, if the road segment is about four mixer lengths long and one mixer
width wide, enter `36` and `2.5`. The numbers do not have to be perfect; the
vehicle ground quads below will show the residual.

### 2. Road polygon

Click the boundary of the drivable road in order. Press **Finish** to close it.
For `0001` this is the diagonal road; for `0059` the horizontal road.

### 3. Walkable polygon

Click the boundary of the walkable yard/site area. Press **Finish**.
For `0061`, expand this to the full paved area where workers move, not just the
central strip.

### 4. Vehicle ground quads

For every vehicle visible on the reference frame, click its four **ground
contact** corners, in this order:

1. front-left
2. front-right
3. rear-right
4. rear-left

Then enter the MOT track id and class (`mixer`, `PC-truck`, `dump-truck`, etc.).
This gives the true footprint and orientation and lets us check the metric scale
against the class dimensions. If a vehicle is partly occluded, skip it or use the
most reliable frame.

If you can annotate the same vehicle at a few more times (e.g. every 5 s), that
is even better; it lets us verify the motion and orientation over the clip.

### 5. Robot route

Click a polyline along the road/yard centerline: start, optional waypoints, then
the goal. Press **Finish**. For `0059`, keep the full road length. For `0061`,
route through the expanded yard.

## JSON format

The annotator writes:

```json
{
  "sequence": "0001",
  "frame_time_s": 5.0,
  "image_size": [1710, 810],
  "calibration": {
    "points": [[660, 780], [900, 780], [1250, 80], [980, 80]],
    "width_m": 10.0,
    "height_m": 40.0
  },
  "road_polygons": [[[660, 800], [950, 800], [1280, 0], [960, 0]]],
  "walkable_polygons": [],
  "vehicles": [
    {
      "track_id": 2,
      "class": "mixer",
      "corners": [[1180, 160], [1400, 60], [1450, 180], [1230, 280]]
    }
  ],
  "route": [[780, 780], [950, 430], [1115, 80]]
}
```

All coordinates are original image pixels. `calibration.points` must be ordered
top-left, top-right, bottom-right, bottom-left. Vehicle corners must be ordered
front-left, front-right, rear-right, rear-left.

If you use an external annotation tool instead, produce this same JSON schema
(or send the raw polygons/points and we will convert them).

## Two-leg routes and scale overrides

The annotator exports a single `route` polyline. To make the robot visit an
intermediate goal before the final one, add a `goals` list of **indices into
`route`**:

```json
"goals": [1, 2]
```

For a three-point route this means leg 1 is `route[0] -> route[1]` and leg 2 is
`route[1] -> route[2]`. The replay advances to the next leg when the robot
reaches the current goal, and reports `goals_reached` / `n_goals`.

If the vehicle-quad check shows a consistent scale error, add an optional
`scale` multiplier:

```json
"scale": 1.23
```

This multiplies every BEV distance and the road width. Prefer fixing the
calibration rectangle dimensions if the error is large; `scale` is a convenient
correction when the rectangle dimensions were uncertain.

If a specific vehicle is much larger than its class prior (for example a long
flatbed PC-truck), add a per-track footprint override instead of scaling the
whole scene:

```json
"vehicles": [
  {
    "track_id": 1,
    "class": "PC-truck",
    "footprint_m": [18.0, 2.6],
    "corners": [[789, 565], [700, 583], [574, 372], [660, 359]]
  }
]
```

The override controls the rendered rectangle and the robot-clearance radius.
The vehicle ground quad is still checked against the override and can reveal
that the quad only covers part of a long trailer.

## How the annotations are used

- `calibration` gives a metric homography; no heuristic scale fit is needed.
- `road_polygons` and `walkable_polygons` become the filled BEV area.
- `vehicles` are projected to BEV and checked against the class priors. The
  annotator's quad center applies a constant BEV position offset to that track,
  removing the systematic axis-aligned-box error. The rectangle **orientation**
  follows the smoothed track tangent, not the quad's long axis, so it stays
  aligned with the path. Large discrepancies mean the calibration rectangle or
  a corner is off.
- `route` becomes the robot's centerline.

Mark the **wheel contact patches** for the vehicle quads if possible. The visible
top corners of a truck include its height, so a quad built from them projects
wider than the true ground footprint; the length and heading remain useful, but
the width residual will be larger.

Run the replay with the annotation file:

```bash
python scripts/cmot_bev.py --sequence 0001 \
    --annotations configs/cmot/0001_annotations.json
```

The script prints the projected vehicle length/width next to the priors before
rendering, so the scale can be checked quickly.

## Reference-frame tips

- Pick a frame where the calibration rectangle is fully visible and the camera
  is not obscured by a passing truck.
- Mark points on the ground, not on the top of a vehicle or a material stack.
- For night scenes (`0059`), use the curb/road edge and avoid glare.
- Keep the same point order every time; the homography assumes it.
