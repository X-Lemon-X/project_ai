"""Checks for sim_core/directional.py. Run: python tests/test_directional.py (or pytest)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim_core import Costs, Expert, World  # noqa: E402
from sim_core.directional import DIRS8, DirectionalExpert  # noqa: E402
from sim_core.geometry import rect_poly  # noqa: E402

HALF = [0.5375, 0.5235]
ROAD = {"width": 4.0, "lane_width": 2.0, "length": 40.0, "shoulder": 1.5}


def world(obstacles=()):
    return World.from_scene({"road": ROAD, "robot": {"half_size": HALF},
                             "obstacles": [{"kind": "box", "pos": [x, y], "size": [sx, sy, 1.0], "yaw_deg": 0.0,
                                            "footprint": [list(p) for p in rect_poly(x, y, sx, sy)]}
                                           for x, y, sx, sy in obstacles]})


def test_empty_road_goes_forward_at_full_speed():
    for conn in (8, 16):
        ex = DirectionalExpert(world(), connectivity=conn)
        d = ex.decide(-10.0, 0.0)
        assert d.status == "ok" and d.angle_deg == 0.0 and d.speed == 1.0


def test_dodges_a_box_ahead_and_never_cuts_it():
    w = world([(0.0, 0.0, 1.0, 1.0)])
    for conn in (8, 16):
        ex = DirectionalExpert(w, connectivity=conn)
        d = ex.decide(-1.6, 0.0)                        # 0.5 m gap to the box front
        assert d.status == "ok" and d.best != 0 and abs(d.angle_deg) > 1   # not straight on
        status, pts, _ = ex.path(-8.0, 0.0)
        assert status == "goal"
        assert (w.clearance(pts) >= ex.grid.margin - 1e-9).all()
        # also between the nodes: check the segments densely
        for a, b in zip(pts[:-1], pts[1:]):
            for t in (0.25, 0.5, 0.75):
                p = a + t * (b - a)
                assert w.clearance(p[None])[0] >= ex.grid.margin - 1e-9


def test_speed_drops_when_the_way_is_short():
    w = world([(0.0, 0.0, 1.0, 7.0)])                   # wall across the asphalt (shoulders stay open)
    ex = DirectionalExpert(w, connectivity=8, brake_dist=1.5)
    k_forward = DIRS8.index((1, 0))
    free = ex.free_along(-1.8, 0.0, ex.angles[k_forward])
    assert free < 1.5                                   # the wall is closer than the braking distance


TUNED = dict(clearance=10.0, safe_dist=1.0, backward=3.0)       # as label_directions.py


def test_centre_pull_off_by_default():
    ex = DirectionalExpert(world(), costs=Costs(**TUNED), connectivity=8)
    for y in (1.5, -1.5, 2.4):
        assert ex.decide(-10.0, y).angle_deg == 0.0     # no reason to come back: straight on


def test_centre_pull_returns_to_the_centre_symmetrically():
    ex = DirectionalExpert(world(), costs=Costs(**TUNED, centre=1.0, centre_tol=0.5), connectivity=8)
    for y in (1.5, 2.4):
        right, left = ex.decide(-10.0, y), ex.decide(-10.0, -y)
        assert right.status == left.status == "ok"
        assert right.angle_deg < 0 and right.angle_deg > -90          # forward and to the right
        assert left.angle_deg == -right.angle_deg                     # mirror image
    for y in (0.0, 0.3, -0.3):                                        # inside the tolerance: no pull
        assert ex.decide(-10.0, y).angle_deg == 0.0
    status, pts, _ = ex.path(-15.0, 2.4)
    assert status == "goal" and abs(pts[-1][1]) <= 0.5 + 1e-9          # ends inside the tolerance band


def test_centre_pull_4_connected_expert():
    ex = Expert(world(), costs=Costs(centre=1.0, centre_tol=0.5))
    assert ex.decide(-10.0, 1.5).action == "R" and ex.decide(-10.0, -1.5).action == "L"
    assert ex.decide(-10.0, 0.0).action == "F"


def test_centre_pull_still_dodges_and_comes_back():
    w = world([(0.0, 0.0, 1.0, 1.0)])                   # box on the centre line
    ex = DirectionalExpert(w, costs=Costs(**TUNED, centre=1.0, centre_tol=0.5), connectivity=8)
    d = ex.decide(-1.6, 0.0)
    assert d.status == "ok" and abs(d.angle_deg) > 1      # still dodges
    status, pts, _ = ex.path(-8.0, 0.0)
    assert status == "goal"
    assert (w.clearance(pts) >= ex.grid.margin - 1e-9).all()
    assert abs(pts[-1][1]) <= 0.5 + 1e-9                # back near the centre after the box
    plain = DirectionalExpert(w, costs=Costs(**TUNED), connectivity=8).path(-8.0, 0.0)[1]
    assert abs(pts[:, 1]).max() <= abs(plain[:, 1]).max() + 1e-9   # the dodge is no wider than without the pull
    assert abs(plain[-1][1]) > 2.0                      # without the pull it stays out on the side


def test_centre_pull_gate_no_cut_back_beside_an_obstacle():
    w = world([(0.0, 0.0, 2.0, 1.0)])                   # box on the centre line, robot passes it at y = 2
    gated = DirectionalExpert(w, costs=Costs(**TUNED, centre=1.0, centre_clear=1.5), connectivity=8)
    plain = DirectionalExpert(w, costs=Costs(**TUNED), connectivity=8)
    for x in (-0.4, 0.0, 0.4):                          # beside the box (gap ~0.95 m): same label as without pull
        assert gated.decide(x, 2.0).best == plain.decide(x, 2.0).best
    assert gated.decide(-10.0, 1.5).angle_deg < 0       # open road far before it: back to the centre
    status, pts, _ = gated.path(-8.0, 0.0)
    assert status == "goal" and abs(pts[-1][1]) <= 0.5 + 1e-9


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("ok")
