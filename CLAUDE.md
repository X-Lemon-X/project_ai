# project_ai — learning to drive around obstacles in Isaac Sim

University AI class project. A wheeled robot (`nomad_r`) drives down a simple
road in Isaac Sim, and a neural network decides how to steer around obstacles
using its sensors.

## Plan

We start with the simplest version that is guaranteed to work, then extend it.
Each level reuses the same scene, data generator and training code.

| Level | Goal | Status |
|---|---|---|
| 1 | Camera image → classifier: **left / straight / right** | in progress |
| 2 | Predict a continuous steering angle (regression) | — |
| 3 | Compare inputs: camera vs lidar vs both | — |
| 4 | Harder scenes: curves, moving obstacles, lighting/texture randomization | — |
| 5 | Behavior cloning from a scripted expert driving full runs | — |
| 6 | Reinforcement learning (Isaac Lab, PPO), starting from the level 5 policy | — |
| 7 | Depth from camera → point cloud → drive from it (3D reconstruction) | — |

Levels 1–3 are a complete project on their own; the rest is extension.

The plan is being refined in `docs/proposals/` (point-mass robot, image-only
policy with 4 actions, lidar for verification, then sequence training).
Where a proposal and this table disagree, check `docs/decisions.md`.

**Key idea:** we don't drive the robot manually to collect data. A script
teleports the robot and obstacles to random poses, takes a camera image, and
computes the correct label from the known geometry. The labels come out
perfect and the data generation runs unattended.

## Environment

- Isaac Sim **6.0.1**, installed at `~/isaacsim`
- Always run scripts with Isaac Sim's Python: `~/isaacsim/python.sh <script>.py`
- `SimulationApp` must be created **before** importing anything from `omni` or `pxr`
- Use plain USD (`pxr`: `UsdGeom`, `Gf`, `UsdLux`) for scene building. The
  `isaacsim.core` helper APIs change between Isaac Sim versions and the
  `pxr` API does not.

## Files

| Path | What it is |
|---|---|
| `scene_gen.py` | Dataset generator: places random obstacles per layout and captures camera + lidar over a grid of robot positions. Uses `isaac_scene.py` |
| `mujoco_scene.py` | MuJoCo version of the scene (renderer only, trial): same layouts via `sim_core/layout.py`, Isaac-like lighting and tone curve. Needs `pip install mujoco`. See `docs/knowledge/mujoco.md` |
| `drive_mujoco.py`, `closed_loop.py` | Closed-loop test in MuJoCo (same options and outputs as `drive.py`; `--directional` for direction models, `--velocity` for velocity models); `closed_loop.py` = renderer-independent policies, episode loop and scoring |
| `compare_renderers.py` | Isaac vs MuJoCo on dataset layouts: side-by-side figure and metrics |
| `isaac_scene.py` | Isaac Sim scene shared by `scene_gen.py` and `drive.py`: road, robot, obstacle pool, camera, lidar. Import only after creating `SimulationApp` |
| `drive.py` | Closed-loop test in Isaac Sim: camera → policy (`net` = `model.ts`, `expert`, `forward`) → F/L/R step, on unseen layouts (default from 100000). Writes `<model dir>/drive/eval.json` + `episodes.jsonl` |
| `nomad_r.usd` | The robot (default prim `/nomad_r_urdf`), with all its sensors |
| `luxonis_oak_d_lite/` | OAK-D Lite camera assets used by the robot |
| `isaac/` | Livox Mid-360 lidar config + helper script |
| `check_dataset.py` | Checks a generated dataset (lidar vs geometry, contact sheets). Plain Python + numpy + Pillow |
| `view_lidar.py` | Interactive viewer: camera image next to a 3D view of the lidar scan and obstacles. Plain Python + matplotlib |
| `sim_core/` | Simulator-free core (numpy only): `geometry.py` polygons (also used by the generator), `world.py` World + occupancy Grid, `expert.py` Dijkstra cost-to-go expert (best action, path), `dataset.py` dataset loader, `layout.py` obstacle layouts from a seed (same draws as Isaac), `motion.py` action → move (discrete or low-pass-filtered direction), `directional.py` prototype expert with 8 / 16 directions + speed. See `docs/knowledge/expert.md` |
| `view_plan.py` | Top-down view of a layout: cost-to-go, blocked cells, expert decisions and paths. Plain Python + matplotlib |
| `dagger.py` | DAgger labeller: labels the frames of `drive.py --save-frames` runs with the expert, adds them as a train part (`<data>/labels_plus_<name>.jsonl`). See `docs/knowledge/training.md` |
| `plan_samples.py` | Plans which positions to render (hot spots, start and recovery sequences) from the geometry, with the directional expert. Uses `sim_core/planning.py` |
| `view_field.py` | Decision field of an expert (one arrow per lattice node), current or directional. Plain Python + matplotlib |
| `scene_gen_mujoco.py` | Dataset generator with MuJoCo (no Isaac Sim): same layouts and output format as `scene_gen.py`; `--plan` = expert-planned hot spots and sequences (0008) |
| `merge_labels.py` | Adds labels of other datasets to a base labels file as training-only rows (image paths rewritten), e.g. grid + planned samples |
| `label_directions.py` | 8-direction + speed labels (tuned directional expert) for any labels file → `<labels>_dir.jsonl`, for `train.py --task dir` |
| `label.py` | Offline labeller: runs the expert on every sample, writes `<data>/labels.jsonl` + `labels_meta.json` |
| `train.py`, `training/` | PyTorch training of the image → L/F/R network (`dataset.py`, `models.py`, `metrics.py`). Run with `.venv/bin/python`. See `docs/knowledge/training.md` |
| `plot_runs.py` | Plots runs (learning curves, test metrics) from `config.json`, `metrics.csv`, `test_metrics.json`. Plain Python + matplotlib |
| `tests/` | Checks of simulator-free code: `python tests/test_motion.py`, `tests/test_dagger.py`, `tests/test_directional.py`, `tests/test_planning.py`, `tests/test_layout.py`, `tests/test_closed_loop.py`, `tests/test_training_dir.py`, `tests/test_generation.py` |
| `requirements-train.txt` | Python packages for labelling and training (not needed for Isaac Sim) |
| `runs/` | Training runs (checkpoints, metrics, `model.ts`). Git-ignored |
| `data/grid/` | Generated output: one `layout_XXXXXX/` folder per obstacle layout |
| `docs/` | Knowledge base (Markdown): facts, proposals, decisions, open questions. Start at `docs/README.md` |
| `inbox/` | Drop zone for raw source documents. Git-ignored except `.gitignore` and `README.md` |
| `notebooks/colab_smoke_test.ipynb` | Colab sanity check of the training pipeline on synthetic data (no Isaac Sim needed) |

## The robot (`nomad_r.usd`)

In `scene_gen.py` the robot is referenced under `/World/Robot`, so the robot's
internal paths start with `/World/Robot/...` in place of `/nomad_r_urdf/...`.

Sensors (paths inside the robot file):

- Cameras: `base_view/sensors_mount/camera_front`, `camera_left`, `camera_right`
- OAK-D Lite RGB: `base_view/sensors_mount/luxonis_oak_d_lite/rgb_camera`
- Lidar: `base_view/sensors_mount/lidar_livox_Mid360`
- IMUs: `base_view/sensors_mount/imu_sensor`, `luxonis_oak_d_lite/imu_imu`

Measured by `scene_gen.py`: size **1.07 × 1.05 × 0.78 m**. The robot file's
root prim has its own transform ops (a translation and a **180° yaw**), and
`XformCommonAPI` fails silently on them. `scene_gen.py` clears them
(`ClearXformOpOrder`), takes the forward yaw from the camera's look direction,
and offsets the pose so the body centre lands where it should and the wheels
touch z = 0. Don't hard-code positions that assume the body is centred on
the origin.

The OAK-D `rgb_camera` in the USD has a 144° FOV (3.37 mm lens on a 20.95 mm
aperture). The real camera has about 69°, which `scene_gen.py` sets by default
(`--cam-fov`).

The lidar's GMO azimuth 0° points **backwards**, and the first scan after a
teleport is stale. Details are in `docs/knowledge/robot-and-sensors.md` and
`docs/knowledge/simulator.md`.

The robot USD contains ROS 2 OmniGraph nodes, joints and rigid bodies.
`scene_gen.py` switches them off, because the robot is teleported, not
simulated.

## Scene generator (`scene_gen.py`)

Per **layout**: place 1–N obstacles on the road, then teleport the robot over
an `nx × ny` grid (distance to the first obstacle × lateral position across
road + shoulders). At every position it saves the OAK-D RGB image, a 2D lidar
scan and the exact geometry. **No labels**: they are computed offline from
the geometry.

```bash
# Watch it in the GUI
~/isaacsim/python.sh scene_gen.py --robot nomad_r.usd --num 3

# Headless dataset (resumable: finished layouts are skipped)
~/isaacsim/python.sh scene_gen.py --robot nomad_r.usd --num 1000 --headless --out data/grid

# Check it (lidar vs geometry, contact sheets) - any Python with numpy + Pillow
python check_dataset.py data/grid --sheets 3
```

| Option | Meaning |
|---|---|
| `--robot` | Robot USD (required) |
| `--num`, `--start` | Number of layouts, index of the first one (each layout has its own seed) |
| `--min-obstacles`, `--max-obstacles` | Obstacles per layout (default 1–3) |
| `--nx`, `--ny` | Grid size (default 5 × 5) |
| `--near`, `--far` | Gap between robot front and first obstacle, closest / farthest grid row (default 1 / 10 m) |
| `--shoulder` | Grass on each side of the road the robot may stand on (default 1.5 m) |
| `--camera` | Camera prim (default OAK-D `rgb_camera`) |
| `--resolution` | Square image size (default 224) |
| `--cam-fov` | Camera FOV override in degrees (default 69; 0 = keep USD) |
| `--lidar`, `--no-lidar` | Lidar prim, or skip lidar |
| `--settle` | Renderer updates after each teleport (default 4) |
| `--obstacles` | Folder of obstacle `.usd/.usda/.usdc` files instead of primitives (base at z = 0) |
| `--out` | Output folder (default `data/grid`) |
| `--seed` | Base RNG seed |
| `--plan` | Expert-planned positions (hot spots, start and recovery sequences, 0008) instead of the grid; `--hotspots`, `--start-seqs`, `--recovery-seqs`, `--start-len`, `--recovery-len`, `--eps` |
| `--headless` | No window |

**World conventions:**

- Z is up, units are metres.
- The road runs along **+X** and is centred at the origin: 40 m long, 2 lanes of
  2 m each (`ROAD_LENGTH`, `LANE_WIDTH`, `NUM_LANES` at the top of `isaac_scene.py`).
- Robot heading is **fixed at 0°** (facing +X). "Left" = +Y.
- The road, lane markings and grass are flat boxes. No road asset is needed.

**Obstacles:** cube, box, wall, cylinder or sphere (no cones), with random
size, yaw and colour. They come from a fixed pool of prims that is hidden and
re-shown for each layout. Footprints are stored as polygons.

**Output:**

```
data/grid/run.json                 # args, git version, camera / lidar / robot / road
data/grid/layout_000123/
  scene.json                       # obstacles (kind, pos, yaw, size, footprint polygon), grid, seed, ...
  samples.jsonl                    # per image: robot_center, dist_ahead, nearest_obstacle, clearances, road_edge, in_fov
  rgb/000.png                      # 224 x 224 RGB
  lidar/000.npy                    # float32[360], 1 deg bins CCW from forward, range from body centre, inf = none
```

Field meanings are in `docs/knowledge/scene-generator.md`.

## Next steps

Status 2026-12-02 (all results in `docs/knowledge/results.md`, open work in `docs/log.md`):

1. ~~Dataset, labeller, ResNet18 / small-CNN runs, closed-loop test~~: done (Isaac `drive.py`,
   MuJoCo `drive_mujoco.py`).
2. ~~DAgger round 1 (L / F / R)~~: done, 98 / 91 % in MuJoCo, 0 collisions.
3. **Main architecture: continuous velocity output** (`train.py --task vel`), 88 / 90 % without
   DAgger; after DAgger round 1 (`resnet18_vel_dagger_r1`, 2026-12-02) 92 / 93 %, off-road
   2 / 2 remains. Road-centre pull in the expert (proposal 0010, `label_directions.py --centre 1
   --centre-clear 1.5`): `resnet18_vel_centregate` 90 / 90 %, never off-road. Next: seeds 1 / 2,
   dense-obstacle benchmark.
4. Open: road-style randomization, memory (proposal 0004,
   reuse the trained encoder), Isaac confirmation of the MuJoCo results.

Isaac closed-loop test (L / F / R models; direction and velocity models only in `drive_mujoco.py`):

```bash
# Watch the network drive (GUI), 0.1 s pause per step
~/isaacsim/python.sh drive.py --model runs/smoke/model.ts --count 3 --delay 0.1
# Evaluate all three policies on the same 100 unseen layouts
~/isaacsim/python.sh drive.py --model runs/smoke/model.ts --policy net expert forward --count 100 --headless
```

Step size: `--step` (forward per F, default 0.2 m), `--side-step` (sideways per
L/R, default 0.2 m), `--side-forward` (forward part of an L/R step, default 0 =
pure sideways as in the expert's labels). An episode succeeds when the robot's
rear is `--goal-after` (1 m) past the last obstacle, because near the road end
the camera sees scenes that were never in the training data. With pure sideways steps the network
can still get stuck alternating L/R in place (it has no memory); `--side-forward 0.1`
avoided that in a first test.

`--filter-alpha a` switches to filtered motion: each decision is a direction
(F = 0, L = +π/2, R = −π/2), smoothed by a first-order IIR low-pass filter
(`angle = a·angle + (1−a)·target`, reset to 0 per episode), and the robot moves
`--step` along the filtered direction. Mixed decisions give diagonal moves, and the
filter's memory damps L/R alternation. `a = 0` means no smoothing; the time constant
is about `−1/ln a` steps (a = 0.7 ≈ 3 steps). The expert's rare B stays a plain backward step.

## Knowledge base

- Read `docs/README.md` before planning larger changes; record decisions in
  `docs/decisions.md` and unresolved points in `docs/open-questions.md`.
- `docs/log.md` is the project log required for the class: add an entry
  (newest first) for each supervisor meeting and each larger work session.
- "Process the inbox" means: for each new file in `inbox/`, extract what is
  relevant into `docs/knowledge/` or `docs/proposals/`, add a row to
  `docs/sources.md`, and never commit the raw file.
- When code changes a fact documented in `docs/knowledge/`, update that page
  in the same change.

## Notes for contributors

- Isaac Sim scene code goes in `isaac_scene.py`, 2D geometry and the expert in
  `sim_core/` (no Isaac imports), training code in `train.py` / `training/`.
  `scene_gen.py` and `drive.py` are thin scripts on top of them.
- Don't commit generated data (`data/`) or large binaries without Git LFS.
  `nomad_r.usd` is about 76 MB.
