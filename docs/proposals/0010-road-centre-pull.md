# 0010 Road-centre pull in the expert

Status: accepted · Date: 2026-12-02 (Patryk; a variant of [0009](0009-right-lane-pull.md))

## Problem

The expert gives no reason to come back to the road: grass and asphalt cost the same, so on
the shoulder with nothing ahead its label is "forward" ([Q15](../open-questions.md)). The
DAgger velocity model `resnet18_vel_dagger_r1` (92 / 93 %) still leaves the road in 2 / 2 runs,
always after dodging too far ([results](../knowledge/results.md#velocity-model-dagger-round-1-2026-12-02)).

## Proposal

Pull the robot towards the **road centre** (y = 0) instead of the right lane (0009):

    penalty += centre · max(0, |y| − centre_tol) / (road_width / 2)

- The scene stays left-right symmetric, so mirror augmentation stays valid (0009 needs
  `--no-flip`).
- `centre_tol` (0.5 m): no pull close to the centre, so the robot doesn't zig-zag.
- The pull is per metre driven, below the obstacle repulsion (10), so dodging still wins.
- **Open-road gate** (`centre_clear`, added after the first test): the pull is active only where
  the gap to every obstacle is ≥ `centre_clear` and nothing blocks the lane within `lookahead`
  (5 m). Without it the network learns "empty image → go to the centre" and cuts back while an
  obstacle is still beside it, outside the camera's 69° view (see the result below).

Implementation: `Costs.centre`, `centre_tol`, `centre_clear` in `sim_core/expert.py` (both
experts), options `--centre`, `--centre-tol`, `--centre-clear` in `label_directions.py` and
`view_field.py`, `--expert-centre*` in `drive_mujoco.py`. Off by default. Labels are offline:
relabel + retrain, no new images.

## Result (2026-12-02)

Expert: 100 / 100 with every tested weight (0, 0.5, 1, 2, with and without the gate). Chosen:
`centre 1`, `centre_tol 0.5`, `centre_clear 1.5`. Networks trained on the same rows as
`resnet18_vel_dagger_r1` (grid + DAgger vel r1 + planned), only relabelled:

| Model | no filter: success / stuck / collision / off-road | filter 0.7 | mean \|y\| (no filter / filter) |
|---|---|---|---|
| `resnet18_vel_dagger_r1` (no pull) | 92 / 6 / 0 / 2 | 93 / 3 / 2 / 2 | 0.93 / 0.87 m |
| `resnet18_vel_centre` (pull, no gate) | 80 / 14 / 6 / 0 | 79 / 12 / 9 / 0 | 0.56 / 0.50 m |
| **`resnet18_vel_centregate`** (pull + gate) | 90 / 8 / 2 / **0** | 90 / 8 / 2 / **0** | 0.67 / 0.68 m |

Details and failure analysis: [results](../knowledge/results.md#road-centre-pull-2026-12-02).

## Open questions

- Is the −2 / −3 points of success against the no-pull model real or noise (one seed)?
- Gate distance (1.5 m) and weight are tuned on the expert only, not on the network.
- With memory ([0004](0004-sequence-training.md)) or side cameras the gate may not be needed.
