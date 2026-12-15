"""The layers and the sweep order of the experimental multi-plane GS (realholo.multiplane).

    python tests/test_multiplane_layers.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from realholo.multiplane import depth_layers, sweep                # noqa: E402


def test_layers_follow_depth_and_drop_empty_slabs():
    # 4 slabs over 10..50 mm: nothing falls in 20..30, so 3 layers remain, nearest first
    depth = np.array([10.0, 12.0, 35.0, 38.0, 50.0, 49.0])
    index, ranges = depth_layers(depth, 4)
    assert index.tolist() == [0, 0, 1, 1, 2, 2]
    assert ranges == [[10.0, 20.0], [30.0, 40.0], [40.0, 50.0]]


def test_points_in_front_of_the_disc_are_the_nearest_layer():
    index, ranges = depth_layers(np.array([-8.0, -6.0, 20.0, 22.0]), 2)
    assert index.tolist() == [0, 0, 1, 1]
    assert ranges[0][0] == -8.0


def test_flat_target_is_one_layer():
    index, ranges = depth_layers(np.full(5, 7.5), 4)
    assert index.tolist() == [0] * 5
    assert ranges == [[7.5, 7.5]]


def test_sweep_goes_near_to_far_and_back():
    assert [sweep(3, s) for s in range(1, 10)] == [0, 1, 2, 2, 1, 0, 0, 1, 2]
    assert [sweep(1, s) for s in range(1, 4)] == [0, 0, 0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
