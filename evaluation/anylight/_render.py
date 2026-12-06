"""Render the AnyLight lighting references with the frozen Cycles studio setup."""

import sys
from pathlib import Path

import bpy
from mathutils import Vector


def render(source, output):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
    scene = bpy.context.scene
    points = [
        obj.matrix_world @ Vector(point)
        for obj in scene.objects
        if obj.type == "MESH"
        for point in obj.bound_box
    ]
    lower = Vector(tuple(min(point[axis] for point in points) for axis in range(3)))
    upper = Vector(tuple(max(point[axis] for point in points) for axis in range(3)))
    center = (lower + upper) / 2
    scale = max(upper - lower)

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 8
    scene.render.resolution_x = scene.render.resolution_y = 1024
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "Medium High Contrast"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1

    scene.world = bpy.data.worlds.new("studio_world")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (0.85, 0.85, 0.85, 1)
    background.inputs["Strength"].default_value = 0.2

    camera = bpy.data.cameras.new("front_camera")
    camera.type = "ORTHO"
    camera.ortho_scale = scale * 1.2
    camera_object = bpy.data.objects.new("front_camera", camera)
    scene.collection.objects.link(camera_object)
    scene.camera = camera_object
    direction = Vector((0, -1, 0))
    camera_object.location = (
        center + direction * scale * 2.4 + Vector((0, 0, 0.06 * scale))
    )
    camera_object.rotation_euler = (
        (center - camera_object.location).to_track_quat("-Z", "Z").to_euler()
    )

    for name, power, size, offset in (
        ("key", 45, 1.8, (0.7, 0.7, 1.1)),
        ("fill", 18, 2.4, (-0.7, 0.6, 0.7)),
        ("rim", 24, 1.8, (0, -0.8, 0.9)),
    ):
        data = bpy.data.lights.new(name, "AREA")
        data.energy = power
        data.shape = "DISK"
        data.size = size
        light = bpy.data.objects.new(name, data)
        scene.collection.objects.link(light)
        tangent = Vector((1, 0, 0))
        light.location = (
            center
            + (direction * offset[0] + tangent * offset[1] + Vector((0, 0, offset[2])))
            * scale
        )
        light.rotation_euler = (
            (center - light.location).to_track_quat("-Z", "Z").to_euler()
        )

    scene.render.filepath = str(output)
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    directory, count = sys.argv[sys.argv.index("--") + 1 :]
    directory = Path(directory)
    for index in range(1, int(count) + 1):
        render(
            directory / f"{index:02d}.glb",
            directory / f"{index:02d}_image2_blender_cycles.png",
        )
