"""Closed-loop test in MuJoCo: drive.py with the MuJoCo renderer instead of Isaac Sim.

Same layouts (sim_core.layout reproduces Isaac's draws for the same seeds), same
policies, motion, goal and scoring (closed_loop.py), same options and output files as
drive.py, so the results are comparable and dagger.py can label --save-frames runs.
Runs on any machine with an OpenGL context (MUJOCO_GL=egl), no NVIDIA GPU needed.

    python3 drive_mujoco.py --model runs/resnet18_001/model.ts --policy net expert forward --count 100
    python3 drive_mujoco.py --model runs/resnet18_001/model.ts --count 20 --filter-alpha 0.7 --out runs/x
    python3 drive_mujoco.py --model runs/resnet18_001/model.ts --count 3 --view --delay 0.05   # watch it

--view opens MuJoCo's viewer: the camera follows the robot (orange box), the driven path
is drawn as a trail (green = still running, red = collision / off-road / stuck). Choose
the camera "cam" in the viewer's left panel for the robot's own view (raw colours, without
the Isaac-like tone curve). Closing the window stops the run.

Writes <out>/episodes.jsonl and <out>/eval.json (default <out> = <model folder>/drive_mujoco).
"""

import argparse
import dataclasses
import json
import os
import random
import time
from pathlib import Path

import numpy as np

from closed_loop import DIR_COSTS, episode_goal, make_policies, run_episode, summarize
from sim_core import World
from sim_core.layout import sample_layout
from sim_core.motion import DirectionalMotion, DiscreteMotion, FilteredMotion, VelocityMotion

HALF_SIZE = [0.5374960117042066, 0.5235000565226859]   # robot half size, data/grid/run.json


class Viewer:
    """MuJoCo passive viewer that follows the robot and draws its path (only with --view)."""

    def __init__(self, delay):
        import mujoco
        import mujoco.viewer
        self.mujoco, self.mjv, self.delay = mujoco, mujoco.viewer, delay
        self.handle, self.scene, self.trail = None, None, []

    @property
    def running(self):
        return self.handle is not None and self.handle.is_running()

    def open(self, scene):
        self.close()
        self.scene = scene
        self.handle = self.mjv.launch_passive(scene.model, scene.data)
        with self.handle.lock():
            self.handle.opt.geomgroup[3] = 1                     # show the robot box
            cam = self.handle.cam
            cam.type = self.mujoco.mjtCamera.mjCAMERA_FREE
            cam.azimuth, cam.elevation, cam.distance = 0.0, -30.0, 9.0   # behind the robot, looking along +x

    def new_episode(self):
        self.trail = []

    def step(self, x, y, action):
        if not self.running:
            raise SystemExit("[drive_mujoco] viewer closed - stopping")
        self.trail.append((x, y))
        self._draw(x, y, (0.11, 0.69, 0.48, 1.0))
        if self.delay:
            time.sleep(self.delay)

    def end_episode(self, status):
        if self.running and self.trail:
            color = (0.11, 0.69, 0.48, 1.0) if status == "success" else (0.89, 0.29, 0.28, 1.0)
            self._draw(*self.trail[-1], color)
            time.sleep(max(0.5, 10 * self.delay))

    def _draw(self, x, y, rgba):
        mj, h = self.mujoco, self.handle
        with h.lock():
            self.scene._place(x, y)                              # robot box + camera to the new position
            h.cam.lookat[:] = (x + 2.0, y, 0.3)
            scn = h.user_scn
            scn.ngeom = 0
            for px, py in self.trail[-scn.maxgeom:]:
                if scn.ngeom >= scn.maxgeom:
                    break
                mj.mjv_initGeom(scn.geoms[scn.ngeom], mj.mjtGeom.mjGEOM_SPHERE, [0.06, 0, 0],
                                [px, py, 0.05], np.eye(3).flatten(), np.array(rgba, dtype=np.float32))
                scn.ngeom += 1
        h.sync()

    def close(self):
        if self.handle is not None:
            self.handle.close()
            self.handle = None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", help="TorchScript model.ts from train.py (needed for --policy net)")
    ap.add_argument("--policy", nargs="+", default=["net"], choices=["net", "expert", "direxpert", "forward"],
                    help="direxpert = 8-direction expert with speed (needs --directional)")
    ap.add_argument("--count", type=int, default=10, help="number of layouts (episodes per policy)")
    ap.add_argument("--start", type=int, default=100000, help="first layout index (keep outside the dataset)")
    ap.add_argument("--seed", type=int, default=0, help="base seed: layout seed = seed * 1e6 + layout")
    ap.add_argument("--min-obstacles", type=int, default=1)
    ap.add_argument("--max-obstacles", type=int, default=3)
    ap.add_argument("--step", type=float, default=0.2, help="forward move of one F step [m]")
    ap.add_argument("--side-step", type=float, default=0.2, help="sideways move of one L / R step [m]")
    ap.add_argument("--side-forward", type=float, default=0.0, help="forward part of an L / R step [m]")
    ap.add_argument("--filter-alpha", type=float, default=None,
                    help="low-pass filtered directions instead of discrete steps (sim_core/motion.py); "
                         "with --directional it filters the velocity")
    ap.add_argument("--directional", action="store_true",
                    help="8-direction actions (direction model from train.py --task dir, or direxpert)")
    ap.add_argument("--velocity", action="store_true",
                    help="continuous (vx, vy) actions (velocity model from train.py --task vel)")
    ap.add_argument("--no-speed", action="store_true", help="with --directional: ignore the speed, full steps")
    ap.add_argument("--min-speed", type=float, default=0.0, help="with --directional: lowest speed used")
    ap.add_argument("--expert-centre", type=float, default=0.0,
                    help="with --policy direxpert: road-centre pull weight of the expert (0010), 0 = off")
    ap.add_argument("--expert-centre-tol", type=float, default=0.5,
                    help="with --policy direxpert: |y| [m] up to which the road-centre pull is 0")
    ap.add_argument("--expert-centre-clear", type=float, default=0.0,
                    help="with --policy direxpert: centre pull only on open road (gap >= this [m])")
    ap.add_argument("--start-x", type=float, default=-17.0)
    ap.add_argument("--start-y", type=float, default=0.0)
    ap.add_argument("--goal-after", type=float, default=1.0,
                    help="success once the robot's rear is this far past the last obstacle [m]")
    ap.add_argument("--goal-x", type=float, default=18.0)
    ap.add_argument("--max-steps", type=int, default=0, help="0 = 3 x the steps of a straight run")
    ap.add_argument("--shoulder", type=float, default=1.5)
    ap.add_argument("--out", help="output folder (default <model folder>/drive_mujoco)")
    ap.add_argument("--save-frames", action="store_true", help="save every camera image to <out>/frames/")
    ap.add_argument("--device", default=None)
    ap.add_argument("--view", action="store_true", help="watch the runs in MuJoCo's viewer window")
    ap.add_argument("--delay", type=float, default=0.0, help="pause per step [s] (with --view)")
    a = ap.parse_args()
    if "net" in a.policy and not a.model:
        ap.error("--policy net needs --model")
    if a.view:
        os.environ["MUJOCO_GL"] = "glfw"   # the viewer needs a window; off-screen renders use it too
    from mujoco_scene import MujocoScene
    viewer = Viewer(a.delay) if a.view else None

    out = Path(a.out) if a.out else (Path(a.model).parent / "drive_mujoco" if a.model else Path("runs/drive_mujoco"))
    out.mkdir(parents=True, exist_ok=True)
    if a.directional and a.velocity:
        ap.error("--directional and --velocity exclude each other")
    mode = "dir" if a.directional else ("vel" if a.velocity else "lfr")
    allowed = {"dir": {"net", "direxpert"}, "vel": {"net"}, "lfr": {"net", "expert", "forward"}}[mode]
    if set(a.policy) - allowed:
        ap.error(f"in mode {mode} the policies are {sorted(allowed)}")
    dir_costs = dataclasses.replace(DIR_COSTS, centre=a.expert_centre, centre_tol=a.expert_centre_tol,
                                    centre_clear=a.expert_centre_clear)
    policies = make_policies(a.policy, a.model, a.device, dir_costs)
    flag = {"lfr": "no --directional / --velocity", "dir": "--directional", "vel": "--velocity"}
    for p in policies:
        if p.name == "net" and p.kind != mode:
            ap.error(f"the model is a {p.kind} model: use {flag[p.kind]}")
    if a.velocity:
        motion = VelocityMotion(a.step, a.filter_alpha or 0.0)
    elif a.directional:
        motion = DirectionalMotion(a.step, a.filter_alpha or 0.0, not a.no_speed, a.min_speed)
    else:
        motion = (DiscreteMotion(a.step, a.side_step, a.side_forward) if a.filter_alpha is None
                  else FilteredMotion(a.step, a.filter_alpha))
    road = {"width": 4.0, "lane_width": 2.0, "length": 40.0, "shoulder": a.shoulder}

    results = {p.name: [] for p in policies}
    t0 = time.time()
    with open(out / "episodes.jsonl", "w") as f:
        for layout in range(a.start, a.start + a.count):
            seed = a.seed * 1_000_000 + layout
            obstacles = sample_layout(random.Random(seed), a.min_obstacles, a.max_obstacles)
            world = World.from_scene({"road": road, "robot": {"half_size": HALF_SIZE}, "obstacles": obstacles})
            goal_x = episode_goal(world, a.goal_x, a.goal_after)
            sc = MujocoScene(obstacles, robot_marker=HALF_SIZE + [0.7755] if a.view else False)
            if viewer:
                viewer.open(sc)
            line = []
            for policy in policies:
                if viewer and not viewer.running:
                    break
                frames = None
                if a.save_frames:
                    frames = out / "frames" / f"layout_{layout:06d}_{policy.name}"
                    frames.mkdir(parents=True, exist_ok=True)
                if viewer:
                    viewer.new_episode()
                ep = run_episode(policy, motion, world, sc.render, goal_x, (a.start_x, a.start_y), a.step,
                                 a.max_steps, frames, on_step=viewer.step if viewer else None)
                if viewer:
                    viewer.end_episode(ep["status"])
                ep = {"layout": layout, "seed": seed, "policy": policy.name, **ep}
                results[policy.name].append(ep)
                f.write(json.dumps({**ep, "obstacles": obstacles}) + "\n")
                f.flush()
                line.append(f"{policy.name} {ep['status']} ({ep['steps']} steps, min clear {ep['min_clearance']})")
            print(f"[drive_mujoco] layout {layout}: {len(obstacles)} obstacles, goal x {goal_x:.1f} | "
                  + " | ".join(line), flush=True)
            if viewer and not viewer.running:
                print("[drive_mujoco] viewer closed - stopping")
                break
    if viewer:
        viewer.close()

    summary = {name: summarize(eps) for name, eps in results.items()}
    (out / "eval.json").write_text(json.dumps({
        "renderer": "mujoco", "args": vars(a), "robot": {"half_size": HALF_SIZE}, "road": road,
        "seconds": round(time.time() - t0, 1), "summary": summary,
    }, indent=2))
    for name, s in summary.items():
        if s["episodes"]:
            print(f"[drive_mujoco] {name:8s} success {s['success_rate']:.2f}  collision {s['collision_rate']:.2f}  "
                  f"off-road {s['off_road_rate']:.2f}  timeout {s['timeout_rate']:.2f}  "
                  f"progress {s['mean_progress']:.2f}  actions {s['actions']}")
    print(f"[drive_mujoco] wrote {out / 'eval.json'} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
