"""Prepare the AnyLight reference pairs and the ImgEdit request manifest."""

import argparse
import json
import shutil
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from evaluation.zip_members import file_hash

ROOT = Path(__file__).resolve().parent
HY3D = "618a310b3d654d6894c221cdda0cccc3"
HY3D_REVISION = "61bf79ec51ea70a98a2ce1bba49240781ca6f4d0"
BLENDER_RELEASE = "https://download.blender.org/release/Blender5.2"
BLENDER_PACKAGE = "blender-5.2.5-linux-x64"
BLENDER_SHA256 = "6a93f1316ea794dec3027129fbc05f48b368184be25a8f993dd0301a6020a204"
ROLES = ("material_preview_image", "blender_render_image")


def fetch_hy3d(output):
    from huggingface_hub import hf_hub_download

    directory = output / "hy3d"
    directory.mkdir(parents=True, exist_ok=True)
    for kind, extension in (("img", "png"), ("glb", "glb")):
        pending = {
            f"{HY3D}/{index}_image.{extension}": directory
            / f"{index}_image.{extension}"
            for index in range(1, 51)
            if not (directory / f"{index}_image.{extension}").is_file()
        }
        if not pending:
            continue
        archive = hf_hub_download(
            "tencent/HY3D-Bench",
            f"synthetic/{kind}/{HY3D}.tar.gz",
            repo_type="dataset",
            revision=HY3D_REVISION,
        )
        with tarfile.open(archive, "r|gz") as source:
            for member in source:
                if member.name in pending:
                    path = pending.pop(member.name)
                    temporary = path.with_suffix(".part")
                    with (
                        source.extractfile(member) as data,
                        temporary.open("wb") as stream,
                    ):
                        shutil.copyfileobj(data, stream)
                    temporary.replace(path)
                if not pending:
                    break
        if pending:
            raise ValueError(f"Missing {len(pending)} frozen {extension} files")


def render_references(output):
    cache = output / "blender"
    executable = cache / BLENDER_PACKAGE / "blender"
    if not executable.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as work:
            work = Path(work)
            archive = work / f"{BLENDER_PACKAGE}.tar.xz"
            with (
                urlopen(f"{BLENDER_RELEASE}/{archive.name}", timeout=180) as response,
                archive.open("wb") as stream,
            ):
                shutil.copyfileobj(response, stream)
            if file_hash(archive) != BLENDER_SHA256:
                raise ValueError("Blender archive checksum differs")
            with tarfile.open(archive) as data:
                data.extractall(work, filter="data")
            (work / BLENDER_PACKAGE).replace(executable.parent)
    subprocess.run(
        [
            executable,
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            ROOT / "_render.py",
            "--",
            output,
        ],
        check=True,
    )


def prepare_requests(output, dataset=None):
    pairs = json.loads((ROOT / "pairs.json").read_text())
    source = dataset or output
    requests = []
    for index, expected in enumerate(pairs, 1):
        relative = (
            Path(f"inputs/material_preview/{index:02d}_image1_material_preview.png"),
            Path(f"references/blender_cycles/{index:02d}_image2_blender_cycles.png"),
        )
        actual = [file_hash(source / path) for path in relative]
        if dataset is not None:
            if actual != expected:
                raise ValueError(f"Archived AnyLight reference differs at pair {index}")
            for path in relative:
                target = output / path
                target.parent.mkdir(parents=True, exist_ok=True)
                if (source / path).resolve() != target.resolve():
                    shutil.copyfile(source / path, target)
        sample_id = f"m1144-anylight-{index:03d}"
        requests.append(
            {
                "sample_id": sample_id,
                "seed": 41 + index,
                "edit_type": "relighting",
                "prompt": "Apply the lighting from image 2 to image 1.",
                "image": [str(Path("/outputs") / path) for path in relative],
                "source_sha256": dict(zip(ROLES, actual, strict=True)),
                "output": f"/outputs/images/imgedit-{sample_id}.png",
            }
        )
    rubric = {
        "text": (ROOT / "rubric.txt").read_text(),
        "labels": [
            "Lighting Transfer Fidelity",
            "Subject and Pose Preservation",
            "Visual Quality",
        ],
    }
    (output / "rubrics.json").write_text(json.dumps({"relighting": rubric}) + "\n")
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in requests)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--recreate", action="store_true")
    args = parser.parse_args()
    if args.recreate:
        fetch_hy3d(args.output)
        render_references(args.output)
        return
    prepare_requests(args.output, args.dataset_dir)


if __name__ == "__main__":
    main()
