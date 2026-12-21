"""Render the frozen Broadside front view and export its reference triangles."""

import shutil
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector


def mesh_vertices(objects, graph):
    for obj in objects:
        evaluated = obj.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        yield from (evaluated.matrix_world @ vertex.co for vertex in mesh.vertices)
        evaluated.to_mesh_clear()


def normalize(objects, graph):
    vertices = list(mesh_vertices(objects, graph))
    low = Vector(min(v[axis] for v in vertices) for axis in range(3))
    high = Vector(max(v[axis] for v in vertices) for axis in range(3))
    scale = Matrix.Scale(1.7 / (high.z - low.z), 4)
    translate = Matrix.Translation(-(low + high) * 0.5)
    for obj in objects:
        obj.matrix_world = scale @ translate @ obj.matrix_world


def write_reference(path, objects, graph):
    vertices, faces = [], []
    for obj in objects:
        evaluated = obj.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        offset = len(vertices) + 1
        vertices.extend(evaluated.matrix_world @ vertex.co for vertex in mesh.vertices)
        for polygon in mesh.polygons:
            indices = polygon.vertices
            for index in range(1, len(indices) - 1):
                faces.append(
                    (
                        offset + indices[0],
                        offset + indices[index],
                        offset + indices[index + 1],
                    )
                )
        evaluated.to_mesh_clear()
    with path.open("w") as stream:
        stream.write(
            "# Broadside VRM ground truth; uniform 1.70m z-height; Blender evaluated rest pose\n"
        )
        stream.writelines(f"v {v.x:.9g} {v.y:.9g} {v.z:.9g}\n" for v in vertices)
        stream.writelines(f"f {a} {b} {c}\n" for a, b, c in faces)


def render_front(path):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 64
    scene.render.resolution_x = scene.render.resolution_y = 768
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True
    scene.world = scene.world or bpy.data.worlds.new("World")
    scene.world.color = (0.8, 0.8, 0.8)
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1)
    background.inputs["Strength"].default_value = 0.7
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "Medium High Contrast"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    for name, position, energy, size in (
        ("key", (3, -3, 4.5), 450, 4),
        ("fill", (-3, 2, 3), 240, 5),
    ):
        light = bpy.data.lights.new(name, "AREA")
        light.energy = energy
        light.size = size
        obj = bpy.data.objects.new(name, light)
        scene.collection.objects.link(obj)
        obj.location = position
    camera = bpy.data.cameras.new("camera")
    camera.type = "ORTHO"
    camera.ortho_scale = 2.15
    obj = bpy.data.objects.new("camera", camera)
    scene.collection.objects.link(obj)
    scene.camera = obj
    obj.location = (0, 3.7, 0)
    obj.rotation_euler = (-obj.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    avatar, directory = (
        Path(arg).resolve() for arg in sys.argv[sys.argv.index("--") + 1 :]
    )
    glb = directory / "avatar.glb"
    shutil.copyfile(avatar, glb)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb), import_pack_images=True)
    objects = [
        obj
        for obj in bpy.context.scene.objects
        if obj.type == "MESH" and not obj.hide_render
    ]
    normalize(objects, bpy.context.evaluated_depsgraph_get())
    write_reference(
        directory / "reference.obj", objects, bpy.context.evaluated_depsgraph_get()
    )
    render_front(directory / "front.png")
