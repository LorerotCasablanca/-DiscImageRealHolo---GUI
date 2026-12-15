"""Build each subject upright in its own viewing position at twelve o'clock."""
import os
from itertools import product
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from build_shark_scene import ANIMATION, INSTANT, Glb, orientation, write_grey, write_ply
from build_window_scene import Icosahedron, Mesh, Tesseract, camera_and_lights
from realholo import radial, window


def build(folder, targets, shark, side, design, preset, band):
    """The five scenes, one per sector; side is "behind" or "front" (or the earlier "entrante" or "uscente")."""
    folder = Path(folder)
    positions, normals, uv, faces, texture = Glb(shark).posed_mesh(ANIMATION, INSTANT)
    # No roll or pitch: the dorsal direction is local +y, not the old shark's 65-degree bank.
    rotation = orientation(20, 0, 0)
    ply = folder / "shark.ply"
    write_ply(ply, positions @ rotation.T, None if normals is None else normals @ rotation.T, uv, faces)
    fish = Mesh("Shark", ply, 0, 0.6)
    if texture:
        fish.texture = folder / "shark.png"
        write_grey(texture[0], fish.texture)
    things = {"Bunny": Mesh("Bunny", Path(targets) / "bun_zipper.ply", -30, 0.85),
              "Dragon": Mesh("Dragon", Path(targets) / "dragon_vrip.ply", -150, 0.8), "Shark": fish,
              "Tesseract": Tesseract("Tesseract"), "Icosahedron": Icosahedron("Icosahedron", folder / "icosahedron.ply")}
    paths = []
    for name in radial.NAMES:
        thing = things[name]
        thing.out = side in ("front", "uscente")
        # Fit the whole bounding box, including the lateral parallax of both ends of the eyebox.
        corners = np.array(list(product(*zip(thing.lo, thing.hi))))
        E = design.eye_distance_mm
        near = 8.0
        radius = (preset.inner_mm + preset.outer_mm) / 2

        def place(size):
            height, depth = (thing.hi - thing.lo)[1:] * size
            mid = (near + depth / 2) * (-1 if thing.out else 1)
            bottom = radius * (1 + mid / E) - height / 2
            return bottom, mid

        def fits(size):
            bottom, mid = place(size)
            x, y, z = (corners - (thing.hi + thing.lo) / 2).T * size
            z += mid
            if z.min() < -95 or z.max() > 145:
                return False
            Y = (y + bottom + (thing.hi[1] - thing.lo[1]) * size / 2) * E / (E + z)
            for eye in design.eyebox_rel:
                X = (-x * E + eye * z) / (E + z)
                if (not window.sees(design, preset, band, X, Y, eye).all()
                        or np.abs(np.degrees(np.arctan2(X, Y))).max() > 28
                        or np.hypot(X, Y).max() > preset.outer_mm - 1
                        or Y.min() < preset.inner_mm + 1):
                    return False
            return True

        lo, hi = 0.0, 2 * preset.outer_mm / np.max(thing.hi - thing.lo)
        for _ in range(32):
            mid = (lo + hi) / 2
            if fits(mid):
                lo = mid
            else:
                hi = mid
        if lo <= 0:
            raise ValueError(f"{name}: no room in its sector")
        pos = thing.origin(lo, 0.0, place(lo)[0], near, E)

        def rel(p):
            return escape(os.path.abspath(p).replace("\\", "/"), {'"': "&quot;"})

        path = folder / (name.lower() + ".xml")
        path.write_text('<scene version="3.0.0">\n' + camera_and_lights(E) + thing.xml(lo, pos, rel)
                        + "</scene>\n", encoding="utf-8")
        paths.append(path)
    return paths
