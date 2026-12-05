"""Render the second AnyLight reference using Blender Cycles on CPU."""

import sys
from pathlib import Path

import bpy
from mathutils import Vector


def render(mesh, target):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(mesh))
    scene = bpy.context.scene
    corners = [
        obj.matrix_world @ Vector(corner)
        for obj in scene.objects
        if obj.type == "MESH"
        for corner in obj.bound_box
    ]
    lower = Vector(tuple(min(point[axis] for point in corners) for axis in range(3)))
    upper = Vector(tuple(max(point[axis] for point in corners) for axis in range(3)))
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
    camera_object = bpy.data.objects.new("front_camera", camera)
    scene.collection.objects.link(camera_object)
    scene.camera = camera_object
    camera.type = "ORTHO"
    camera.ortho_scale = scale * 1.2
    front = Vector((0, -1, 0))
    right = Vector((1, 0, 0))
    scene.camera.location = center + front * scale * 2.4 + Vector((0, 0, 0.06 * scale))
    scene.camera.rotation_euler = (
        (center - scene.camera.location).to_track_quat("-Z", "Z").to_euler()
    )
    for name, power, size, (x, y, z) in (
        ("key", 45, 1.8, (0.7, 0.7, 1.1)),
        ("fill", 18, 2.4, (-0.7, 0.6, 0.7)),
        ("rim", 24, 1.8, (0, -0.8, 0.9)),
    ):
        light = bpy.data.lights.new(name, "AREA")
        light.energy, light.shape, light.size = power, "DISK", size
        obj = bpy.data.objects.new(name, light)
        scene.collection.objects.link(obj)
        obj.location = center + (front * x + right * y + Vector((0, 0, z))) * scale
        obj.rotation_euler = (center - obj.location).to_track_quat("-Z", "Z").to_euler()

    temporary = target.with_suffix(".tmp.png")
    scene.render.filepath = str(temporary)
    bpy.ops.render.render(write_still=True)
    temporary.replace(target)


def main():
    root = Path(sys.argv[sys.argv.index("--") + 1])
    folder = root / "references/blender_cycles"
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(1, 51):
        output = folder / f"{index:02d}_image2_blender_cycles.png"
        if not output.is_file():
            render(root / "hy3d" / f"{index}_image.glb", output)


if __name__ == "__main__":
    main()
