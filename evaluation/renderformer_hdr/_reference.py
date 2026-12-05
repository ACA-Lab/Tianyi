"""Render paired HDR references with Blender Cycles for the frozen GSO scenes."""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import bpy
import mathutils
import numpy as np


def make_material(spec, name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    emission = spec["emissive"]
    if max(emission) > 0:
        shader = nodes.new("ShaderNodeEmission")
        shader.inputs["Color"].default_value = (*spec["diffuse"], 1.0)
        shader.inputs["Strength"].default_value = float(emission[0])
        links.new(shader.outputs["Emission"], output.inputs["Surface"])
    else:
        shader = nodes.new("ShaderNodeBsdfPrincipled")
        shader.inputs["Base Color"].default_value = (*spec["diffuse"], 1.0)
        shader.inputs["Roughness"].default_value = float(spec["roughness"])
        f0 = max(0.0001, min(0.95, float(sum(spec["specular"]) / 3.0)))
        ior = (1.0 + math.sqrt(f0)) / (1.0 - math.sqrt(f0))
        if shader.inputs.get("IOR") is not None:
            shader.inputs["IOR"].default_value = ior
        shader.inputs["Metallic"].default_value = 0.0
        links.new(shader.outputs["BSDF"], output.inputs["Surface"])
    return mat


def import_obj(path):
    before = set(bpy.context.scene.objects)
    bpy.ops.wm.obj_import(filepath=str(path), forward_axis="NEGATIVE_Z", up_axis="Y")
    imported = [obj for obj in bpy.context.scene.objects if obj not in before]
    if not imported:
        raise RuntimeError(f"OBJ import produced no objects: {path}")
    return imported


def camera_for(spec):
    data = bpy.data.cameras.new("M001265_camera")
    data.type = "PERSP"
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = 36.0
    data.lens = data.sensor_width / (2.0 * math.tan(math.radians(spec["fov"]) / 2.0))
    camera = bpy.data.objects.new("M001265_camera", data)
    bpy.context.collection.objects.link(camera)
    camera.location = spec["position"]
    direction = np.asarray(spec["look_at"], dtype=np.float64) - np.asarray(
        spec["position"], dtype=np.float64
    )
    camera.rotation_euler = (
        mathutils.Vector(direction.tolist()).to_track_quat("-Z", "Y").to_euler()
    )
    bpy.context.scene.camera = camera


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--samples", type=int, default=4096)
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    a = parser.parse_args(argv)
    a.output.mkdir(parents=True, exist_ok=True)
    scenes = json.loads(Path(__file__).with_name("scenes.json").read_text())

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = scene.render.resolution_y = a.resolution
    scene.cycles.samples = a.samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.01
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "32"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = min(16, os.cpu_count() or 16)
    scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.0
    scene.cycles.device = "GPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "CUDA"
    prefs.get_devices()
    for device in prefs.devices:
        device.use = device.type == "CUDA"
    if not any(device.use for device in prefs.devices):
        raise RuntimeError("Blender Cycles did not find a CUDA device")

    for row in scenes:
        sid = row["sample_id"]
        scene_path = a.prepared / sid / "scene.json"
        cfg = json.loads(scene_path.read_text())
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.context.scene.camera = None
        for key, obj_spec in cfg["objects"].items():
            mesh_path = a.prepared / sid / "split" / f"{key}.obj"
            imported = import_obj(mesh_path)
            mat = make_material(obj_spec["material"], f"{sid}_{key}_material")
            for obj in imported:
                if obj.type == "MESH":
                    obj.data.materials.clear()
                    obj.data.materials.append(mat)
                    obj.rotation_mode = "XYZ"
                    obj.rotation_euler = (0.0, 0.0, 0.0)
        camera_for(cfg["cameras"][0])
        scene.render.filepath = str(a.output / f"{sid}.exr")
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(str(a.output / f"{sid}.exr"), check_existing=False)
        channels = int(image.channels)
        pixels = (
            np.asarray(image.pixels[:], dtype=np.float32)
            .reshape(a.resolution, a.resolution, channels)[..., :3]
            .copy()
        )
        np.save(a.output / f"{sid}.npy", pixels)
        bpy.data.images.remove(image)


if __name__ == "__main__":
    main()
