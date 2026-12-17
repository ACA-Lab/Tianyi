"""Prepare the shared DreamMat controls with Blender 3.1.2 on an A100."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from evaluation.gso_registered_data import (
    fetch_reference,
    rendering_archive,
    save_checked,
)

SOURCE = "https://raw.githubusercontent.com/zzzyuqing/DreamMat/49408816be285ff424eaca760ff5bf762a328d3b/controlnet_train"
SCRIPTS = {
    "blender_script_geometry.py": "06ef090839a0efc633e6669ef588e7c71b53ee06ea63300534d1ad9619754924",
    "blender_script_light.py": "0c87620948ce330de43bfaf1004b239beabcbbda148a3974811cb5eea0027e9a",
}


def download_scripts(root):
    for name, digest in SCRIPTS.items():
        with urlopen(f"{SOURCE}/{name}", timeout=90) as source:
            save_checked(root / name, source.read(), digest)
    patch = Path(__file__).with_name("dreammat-blender.patch")
    subprocess.run(
        ["patch", "--ignore-whitespace", "--fuzz=0", "-p2", "-i", str(patch.resolve())],
        cwd=root,
        check=True,
    )


def load_fixtures():
    return json.loads(
        Path(__file__).with_name("fixtures.json").read_text(encoding="utf-8")
    )


def prepare_gallery(work, fixtures):
    with ZipFile(rendering_archive()) as archive:
        for position, fixture in enumerate(fixtures):
            directory = work / "gallery" / f"object_{position:03d}"
            directory.mkdir(parents=True, exist_ok=True)
            for index, row in enumerate(fixture["gallery"]):
                target = directory / f"{index}.png"
                save_checked(target, archive.read(row["member"]), row["sha256"])


def render_controls(work, fixtures, blender):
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
        download_scripts(env_dir)
        (env_dir / "map1").mkdir()
        (env_dir / "map1/map1.exr").symlink_to(
            blender.parent / "3.1/datafiles/studiolights/world/studio.exr"
        )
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
                    str(blender),
                    "-b",
                    "--python-exit-code",
                    "1",
                    "-P",
                    str(env_dir / script),
                    "--",
                    *settings,
                    *options,
                ],
                check=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender", type=Path, required=True)
    args = parser.parse_args()
    work = (
        Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")).resolve()
        / "tianyi/dreammat"
    )
    fixtures = load_fixtures()
    prepare_gallery(work, fixtures)
    render_controls(work, fixtures, args.blender.resolve(strict=True))


if __name__ == "__main__":
    main()
