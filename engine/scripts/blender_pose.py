"""Run inside Blender: pose a rigged .fbx and write its mesh for scripts/build_duo_scene.py.

    blender -b --factory-startup --python scripts/blender_pose.py -- --fbx Jaws_1_0.fbx --out shark.npz \
        --action SharkALL_BiteLeft --frame 41 --bones _02 _03

The mesh is posed at one frame of one of its actions (no --action: the bind pose); with --bones only those bones take
the action's pose (their local transforms at that frame) and every other bone stays at rest, e.g. the jaws of a bite
on a straight body. Written: every triangle corner (positions, split normals, texture coordinates with v from the top
of the image, as in glTF and Mitsuba's .ply), the material of each triangle, and for each material its diffuse and
opacity images, found next to the .fbx or in a sibling "textures" folder by name whatever their extension. Axes: the
model's frame of scripts/build_shark_scene.py.orientation (+y up, head along +z, +x the model's left), from --forward
and --up of the .fbx as Blender imports it.
"""
import argparse
import glob
import os
import sys

import bpy
import numpy as np

AXES = {"x": 0, "y": 1, "z": 2}


def axis(text):
    sign = -1.0 if text.startswith("-") else 1.0
    v = np.zeros(3)
    v[AXES[text.lstrip("+-")]] = sign
    return v


def find_image(fbx, image):
    """The file of a Blender image: its own path if it exists, else the same stem next to the .fbx or in textures/."""
    path = bpy.path.abspath(image.filepath)
    if os.path.isfile(path):
        return path
    stem = os.path.splitext(os.path.basename(path.replace("\\", "/")))[0].lower()
    here = os.path.dirname(fbx)
    for folder in (here, os.path.join(here, "textures"), os.path.join(os.path.dirname(here), "textures")):
        for f in sorted(glob.glob(os.path.join(folder, "*"))):
            if os.path.splitext(os.path.basename(f))[0].lower() == stem:
                return f
    return ""


def images(fbx, material):
    """(diffuse, opacity) files of a material: the images feeding the Principled BSDF's Base Color and Alpha."""
    out = {"Base Color": "", "Alpha": ""}
    if material is None or not material.use_nodes:
        return "", ""
    for node in material.node_tree.nodes:
        if node.type == "TEX_IMAGE" and node.image:
            for socket in node.outputs:
                for link in socket.links:
                    if link.to_socket.name in out:
                        out[link.to_socket.name] = find_image(fbx, node.image)
    return out["Base Color"], out["Alpha"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fbx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--action", default="", help="action name (the part after 'Armature|' will do)")
    ap.add_argument("--frame", type=float, default=1.0)
    ap.add_argument("--bones", nargs="*", default=None, help="only these bones take the action's pose")
    ap.add_argument("--forward", default="+x", help="the model's head direction as Blender imports it")
    ap.add_argument("--up", default="+z", help="the model's up direction as Blender imports it")
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=a.fbx)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if arm is not None:
        arm.animation_data_create()
        arm.animation_data.action = None
        for pb in arm.pose.bones:
            pb.matrix_basis.identity()
        if a.action:
            acts = [x for x in bpy.data.actions if x.name == a.action or x.name.split("|")[-1] == a.action]
            if not acts:
                raise SystemExit(f"no action {a.action!r}; there are "
                                 + ", ".join(x.name.split("|")[-1] for x in bpy.data.actions))
            arm.animation_data.action = acts[0]
            if getattr(acts[0], "slots", None):
                arm.animation_data.action_slot = acts[0].slots[0]
            bpy.context.scene.frame_set(int(a.frame), subframe=a.frame - int(a.frame))
            if a.bones is not None:
                missing = set(a.bones) - {pb.name for pb in arm.pose.bones}
                if missing:
                    raise SystemExit(f"no bones {sorted(missing)}")
                basis = {pb.name: pb.matrix_basis.copy() for pb in arm.pose.bones if pb.name in a.bones}
                arm.animation_data.action = None
                for pb in arm.pose.bones:
                    pb.matrix_basis.identity()
                    if pb.name in basis:
                        pb.matrix_basis = basis[pb.name]
        bpy.context.view_layer.update()

    f, u = axis(a.forward), axis(a.up)
    R = np.stack([np.cross(u, f), u, f])          # rows: the model's left, up, head in Blender's axes
    dg = bpy.context.evaluated_depsgraph_get()
    P, N, UV, M, mats = [], [], [], [], []
    for ob in meshes:
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        W = np.array(ob.matrix_world)
        co = np.array([v.co for v in me.vertices]) @ W[:3, :3].T + W[:3, 3]
        normals = np.array([n.vector for n in me.corner_normals]) @ np.linalg.inv(W[:3, :3])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        uv = np.array([d.uv[:] for d in me.uv_layers[0].data]) if me.uv_layers else np.zeros((len(me.loops), 2))
        loops = np.array([t.loops[:] for t in me.loop_triangles]).ravel()
        verts = np.array([me.loops[i].vertex_index for i in range(len(me.loops))])[loops]
        slot = [s.material for s in ob.material_slots]
        base = len(mats)
        for m in slot:
            mats.append((m.name if m else "none",) + images(a.fbx, m))
        P.append(co[verts] @ R.T)
        N.append(normals[loops] @ R.T)
        UV.append(np.stack([uv[loops, 0], 1.0 - uv[loops, 1]], axis=1))
        M.append(base + np.array([t.material_index for t in me.loop_triangles]))
        ev.to_mesh_clear()
    P, N, UV, M = (np.concatenate(x) for x in (P, N, UV, M))
    np.savez(a.out, positions=P, normals=N, uv=UV, material=M, materials=np.array(mats),
             pose=np.array(f"{a.action or 'bind pose'}" + (f" frame {a.frame:g}" if a.action else "")
                           + (f", only {' '.join(a.bones)}" if a.action and a.bones is not None else "")))
    print(f"{os.path.basename(a.fbx)}: {len(M)} triangles, {len(mats)} materials -> {a.out}")
    for name, diffuse, opacity in mats:
        print(f"  {name}: {os.path.basename(diffuse) or '-'} / opacity {os.path.basename(opacity) or '-'}")


main()
