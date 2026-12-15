"""Triangle geometry and diffuse image maps shared by the scene editor and its Mitsuba exporter."""
from dataclasses import dataclass
import io
import json
from pathlib import Path
import shutil
import struct

import numpy as np
from PIL import Image


@dataclass
class Surface:
    vertices: slice
    faces: np.ndarray  # local to the vertex slice
    image: Image.Image | None


@dataclass
class ModelMesh:
    vertices: np.ndarray
    faces: np.ndarray
    uv: np.ndarray  # v=0 at the top, both for the preview upload and Mitsuba
    surfaces: list[Surface]
    planar_uv: bool


def _read_scene(path):
    import trimesh

    if path.suffix.lower() == ".glb":
        # Trimesh drops TEXCOORD_0 on primitives with no material. Assign the glTF default
        # material in memory so attaching an image later still uses the author's UV layout.
        with path.open("rb") as src:
            magic, version, length, size, kind = struct.unpack("<4sIII4s", src.read(20))
            if (magic, version, kind) == (b"glTF", 2, b"JSON") and size <= length - 20:
                header = json.loads(src.read(size))
                unmapped = [p for mesh in header.get("meshes", []) for p in mesh["primitives"]
                            if "material" not in p and "TEXCOORD_0" in p["attributes"]]
                if unmapped:
                    materials = header.setdefault("materials", [])
                    for p in unmapped:
                        p["material"] = len(materials)
                    materials.append({})
                    data = json.dumps(header, separators=(",", ":")).encode()
                    data += b" " * (-len(data) % 4)
                    stream = io.BytesIO()
                    stream.write(struct.pack("<4sIII4s", magic, version, length - size + len(data), len(data), kind))
                    stream.write(data)
                    shutil.copyfileobj(src, stream)
                    stream.seek(0)
                    return trimesh.load_scene(stream, file_type="glb", resolver=trimesh.resolvers.FilePathResolver(path),
                                              process=False)
    return trimesh.load_scene(path, process=False)


def load_mesh(path):
    import trimesh

    name = Path(path).name
    try:
        scene = _read_scene(Path(path))
        groups = {}
        for node in scene.graph.nodes_geometry:
            matrix, key = scene.graph[node]
            mesh = scene.geometry[key]
            if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
                continue
            v = trimesh.transform_points(mesh.vertices, matrix)
            f = mesh.faces[:, ::-1] if np.linalg.det(matrix[:3, :3]) < 0 else mesh.faces
            mat = getattr(mesh.visual, "material", None)
            image = getattr(mat, "baseColorTexture", None)
            if image is None:
                # OBJ without a material library gets a synthetic solid PIL image from trimesh.
                diffuse = getattr(mat, "image", None)
                if diffuse is not None and diffuse.format is not None:
                    image = diffuse
            uv = getattr(mesh.visual, "uv", None)
            if uv is not None:
                uv = np.array(uv, dtype=np.float32)
                if uv.shape != (len(v), 2) or not np.isfinite(uv).all():
                    raise ValueError("invalid texture coordinates")
                uv[:, 1] = 1 - uv[:, 1]
            if id(image) not in groups:
                if image is not None:
                    image.load()
                groups[id(image)] = (image, [])
            groups[id(image)][1].append((v, f, uv))
    except Exception as e:  # trimesh and its image decoders raise format-specific exceptions
        raise ValueError(f"{name} cannot be read: {e}") from e
    if not groups:
        raise ValueError(f"{name} has no triangles (an empty file or a point cloud).")

    vertices, faces, coords, surfaces = [], [], [], []
    start = 0
    for image, parts in groups.values():
        local, count = [], 0
        for v, f, uv in parts:
            vertices.append(v)
            local.append(f + count)
            coords.append(uv if uv is not None else np.full((len(v), 2), np.nan, np.float32))
            count += len(v)
        local = np.concatenate(local)
        surfaces.append(Surface(slice(start, start + count), local, image))
        faces.append(local + start)
        start += count
    v, uv = np.concatenate(vertices), np.concatenate(coords)
    if not np.isfinite(v).all():
        raise ValueError(f"{name} has vertices that are not numbers.")
    extent = np.ptp(v, axis=0)
    if extent.max() <= 0:
        raise ValueError(f"{name} has no extent.")
    missing = np.isnan(uv[:, 0])
    if missing.any():
        axes = np.sort(np.argsort(extent)[-2:])
        uv[missing] = (v[missing][:, axes] - v.min(0)[axes]) / np.maximum(extent[axes], 1e-12)
        uv[missing, 1] = 1 - uv[missing, 1]
    return ModelMesh(v, np.concatenate(faces), uv, surfaces, bool(missing.any()))


def read_texture(path):
    try:
        with Image.open(path) as image:
            return image.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        raise ValueError(f"Cannot read texture {path}: {e}") from e
