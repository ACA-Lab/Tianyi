"""Render the paired HDR references with Blender Cycles."""

import json
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def material(spec, name):
    result = bpy.data.materials.new(name)
    result.use_nodes = True
    nodes = result.node_tree.nodes
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    if max(spec["emissive"]) > 0:
        shader = nodes.new("ShaderNodeEmission")
        shader.inputs["Color"].default_value = (*spec["diffuse"], 1.0)
        shader.inputs["Strength"].default_value = spec["emissive"][0]
        surface = shader.outputs["Emission"]
    else:
        shader = nodes.new("ShaderNodeBsdfPrincipled")
        shader.inputs["Base Color"].default_value = (*spec["diffuse"], 1.0)
        shader.inputs["Roughness"].default_value = spec["roughness"]
        f0 = max(0.0001, min(0.95, sum(spec["specular"]) / 3))
        shader.inputs["IOR"].default_value = (1 + math.sqrt(f0)) / (1 - math.sqrt(f0))
        shader.inputs["Metallic"].default_value = 0
        surface = shader.outputs["BSDF"]
    result.node_tree.links.new(surface, out.inputs["Surface"])
    return result


def setup_scene():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 4096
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
    scene.render.resolution_x = scene.render.resolution_y = 256
    scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.0
    return scene


def render(scene, folder, output):
    spec = json.loads((folder / "scene.json").read_text())
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for key, config in spec["objects"].items():
        previous = set(scene.objects)
        bpy.ops.wm.obj_import(
            filepath=str(folder / "split" / f"{key}.obj"),
            forward_axis="NEGATIVE_Z",
            up_axis="Y",
        )
        imported = [obj for obj in scene.objects if obj not in previous]
        if not imported:
            raise ValueError(f"Missing geometry for {key} in {folder.name}")
        shader = material(config["material"], key)
        for obj in imported:
            if obj.type == "MESH":
                obj.data.materials.clear()
                obj.data.materials.append(shader)
                obj.rotation_mode = "XYZ"
                obj.rotation_euler = (0, 0, 0)

    camera = spec["cameras"][0]
    data = bpy.data.cameras.new("camera")
    data.type = "PERSP"
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = 36
    data.lens = 36 / (2 * math.tan(math.radians(camera["fov"]) / 2))
    obj = bpy.data.objects.new("camera", data)
    bpy.context.collection.objects.link(obj)
    obj.location = camera["position"]
    direction = np.asarray(camera["look_at"], dtype=np.float64) - camera["position"]
    obj.rotation_euler = Vector(direction.tolist()).to_track_quat("-Z", "Y").to_euler()
    scene.camera = obj

    path = output / f"{folder.name}.exr"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(str(path), check_existing=False)
    pixels = np.asarray(image.pixels[:], dtype=np.float32).reshape(
        256, 256, image.channels
    )
    np.save(output / f"{folder.name}.npy", pixels[..., :3])
    bpy.data.images.remove(image)


if __name__ == "__main__":
    root = Path(sys.argv[sys.argv.index("--") + 1])
    references = root / "references"
    references.mkdir(exist_ok=True)
    scene = setup_scene()
    for folder in sorted((root / "scenes").iterdir()):
        render(scene, folder, references)
