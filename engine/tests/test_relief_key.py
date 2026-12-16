"""Where a patch target stands, in the words of its viewing key (realholo.report.depth_text).

    python -m pytest tests/test_relief_key.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from realholo.report import depth_text                             # noqa: E402


def test_target_behind_the_disc_follows_the_head():
    where, cue = depth_text(6.0, 19.0)
    assert "**behind**" in where and "nearest point at 6 mm" in where
    assert "follows your head" in cue


def test_relief_is_in_front_of_the_disc_and_moves_against_the_head():
    where, cue = depth_text(-12.0, -0.4)
    assert "**in front of**" in where and "behind" not in where
    assert "from 0.4 to\n12.0 mm towards you" in where
    assert "opposite way to your head" in cue


def test_target_across_the_disc_straddles_it():
    where, cue = depth_text(-12.0, 12.0)
    assert "**straddles**" in where and "12.0 mm in front" in where
    assert "opposite way" in cue and "follows your head" in cue
