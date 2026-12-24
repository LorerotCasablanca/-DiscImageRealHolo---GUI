"""The white LED's spectral samples (realholo.eye): weights sum to 1, they cover 430-690 nm, the luminous centre
lies where a hologram should be designed (about 560 nm, not at the 650 nm of the laser) and a deeper scene asks for
more samples.

    python tests/test_white_led.py          (or pytest)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from realholo.config import Design                                 # noqa: E402
from realholo.eye import WHITE_LED_NM, white_led_centroid, white_led_samples, white_sample_count  # noqa: E402


def test_white_led_samples():
    lam, w = white_led_samples(21)
    assert len(lam) == len(w) == 21
    assert abs(sum(w) - 1.0) < 1e-9
    assert (lam[0], lam[-1]) == WHITE_LED_NM
    centre = sum(a * b for a, b in zip(lam, w))
    assert 540.0 < centre < 590.0 and abs(centre - white_led_centroid()) < 10.0


def test_white_sample_count_grows_with_depth():
    d = Design(wavelength_nm=560.0)
    shallow, deep = white_sample_count(d, 2.0), white_sample_count(d, 18.0)
    assert 9 <= shallow < deep <= 31


if __name__ == "__main__":
    test_white_led_samples()
    test_white_sample_count_grows_with_depth()
    print("white LED samples: OK")
