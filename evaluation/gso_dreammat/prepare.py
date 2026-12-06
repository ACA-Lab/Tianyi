import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from evaluation.gso_registered_data import (
    fetch_reference,
    rendering_archive,
    save_checked,
)

ROOT = Path("/opt/tianyi/dreammat/controlnet_train")
BLENDER_STUDIO_LIGHT = Path(
    "/opt/blender-3.1.2/3.1/datafiles/studiolights/world/studio.exr"
)


def load_fixtures():
    return json.loads(
        Path(__file__).with_name("fixtures.json").read_text(encoding="utf-8")
    )


def prepare_gallery(work, fixtures):
    gallery = []
    with ZipFile(rendering_archive()) as archive:
        for position, fixture in enumerate(fixtures):
            directory = work / "gallery" / f"object_{position:03d}"
            directory.mkdir(parents=True, exist_ok=True)
            for index, row in enumerate(fixture["gallery"]):
                target = directory / f"{index}.png"
                save_checked(target, archive.read(row["member"]), row["sha256"])
                gallery.append(target)
    return gallery


def render_controls(work, fixtures):
    meshes = work / "meshes"
    meshes.mkdir(parents=True, exist_ok=True)
    object_files = []
    for position, fixture in enumerate(fixtures):
        mesh = meshes / f"object_{position:03d}"
        mesh.mkdir(exist_ok=True)
        reference = fetch_reference(fixture, mesh).resolve()
        name = mesh / f"object_{position:03d}.obj"
        if not name.is_symlink():
            name.symlink_to(reference)
        object_files.append(str(name.absolute()))

    with TemporaryDirectory(prefix="dreammat-light-") as temporary:
        env_dir = Path(temporary)
        (env_dir / "map1").mkdir()
        (env_dir / "map1/map1.exr").symlink_to(BLENDER_STUDIO_LIGHT)
        manifest = env_dir / "objects.json"
        manifest.write_text(json.dumps(object_files), encoding="utf-8")
        settings = [
            "--object_list_json",
            str(manifest),
            "--output_dir",
            str(work / "controls"),
            "--num_images",
            "2",
            "--elevation",
            "30",
            "--device",
            "CUDA",
        ]
        for script, options in (
            ("blender_script_geometry.py", []),
            ("blender_script_light.py", ["--env_dir", str(env_dir)]),
        ):
            subprocess.run(
                [
                    "blender",
                    "-b",
                    "--python-exit-code",
                    "1",
                    "-P",
                    str(ROOT / script),
                    "--",
                    *settings,
                    *options,
                ],
                check=True,
            )
