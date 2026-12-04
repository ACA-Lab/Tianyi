"""Export MeshCoder geometry inside the isolated Blender container."""

import signal
from pathlib import Path
from textwrap import indent

import trimesh
from llama_recipes.blender_scripts import bpy_lib


def main():
    source = Path("/input/code.py")
    _, body = source.read_text().split("delete_all()")
    script = (
        "def obtain_mesh():\n    delete_all()\n"
        + indent(body.strip("\n"), "    ")
        + "\n    return get_faces()"
    )
    namespace = vars(bpy_lib).copy()
    signal.alarm(10)
    try:
        exec(compile(script, str(source), "exec"), namespace)
        vertices, faces = namespace["obtain_mesh"]()
    finally:
        signal.alarm(0)
    trimesh.Trimesh(
        vertices=vertices.cpu().numpy(), faces=faces.cpu().numpy(), process=False
    ).export("/output/mesh.ply")


if __name__ == "__main__":
    main()
