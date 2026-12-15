"""Five independent views. Angles increase clockwise from twelve on the data side."""
import numpy as np


NAMES = ("Dragon", "Icosahedron", "Shark", "Tesseract", "Bunny")
LEGACY_NAMES = ("Drago", "Icosaedro", "Squalo", "Tesseract", "Coniglio")     # the Italian names of earlier sidecars
DEGREES = (30, 90, 180, 270, 330)
ANGLES = np.radians(DEGREES)
_ENDS = (ANGLES + np.r_[ANGLES[1:], ANGLES[0] + 2 * np.pi]) / 2


def canonical(name):
    """The English name of a target, lowercase, from its English or its earlier Italian name (any case)."""
    key = str(name).lower()
    for new, old in zip(NAMES, LEGACY_NAMES):
        if key == old.lower():
            return new.lower()
    return key


def sector(theta):
    return np.searchsorted(_ENDS, np.remainder(theta, 2 * np.pi), side="right") % len(ANGLES)


def local_cloud(cloud, index):
    mask = cloud["sector"] == index
    return {k: (v if k == "eyes" else v[mask]) for k, v in cloud.items() if k != "sector"}
