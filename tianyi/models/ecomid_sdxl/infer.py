"""Generate a product portrait with SDXL EcomID and its published reference image."""

import json
import shutil
from pathlib import Path
from zipfile import ZipFile

from filelock import FileLock
from huggingface_hub import hf_hub_download
from torch.hub import download_url_to_file, get_dir

from tianyi.models.comfy_video import run_text_workflow


def prepare_assets(work, config):
    paths_file = work / "paths.yaml"
    paths = json.loads(paths_file.read_text())
    paths["tianyi"].update(diffusers="diffusers", ecomid_assets="ecomid_assets")
    paths_file.write_text(json.dumps(paths))

    base = config["base"]
    for name in base["files"]:
        cached = hf_hub_download(base["repo_id"], name, revision=base["revision"])
        dest = work / "models" / "diffusers" / "sdxl" / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.symlink_to(cached)

    assets = work / "models" / "ecomid_assets"
    assets.mkdir()
    eva = Path(hf_hub_download(**config["eva"]))
    (assets / eva.name).symlink_to(eva)
    face_dir = assets / "insightface" / "models" / "antelopev2"
    face_dir.mkdir(parents=True)
    with ZipFile(hf_hub_download(**config["face_analysis"])) as archive:
        for item in archive.infolist():
            name = Path(item.filename)
            if name.suffix == ".onnx":
                with (
                    archive.open(item) as src,
                    (face_dir / name.name).open("wb") as dst,
                ):
                    shutil.copyfileobj(src, dst)

    detector_dir = assets / "facexlib"
    detector_dir.mkdir()
    cache = Path(get_dir()) / "checkpoints" / "facexlib"
    cache.mkdir(parents=True, exist_ok=True)
    for spec in config["face_restoration"]:
        name = spec["url"].rsplit("/", 1)[-1]
        cached = cache / name
        with FileLock(str(cached) + ".lock"):
            if not cached.exists():
                download_url_to_file(
                    spec["url"], str(cached), hash_prefix=spec["sha256"]
                )
        (detector_dir / name).symlink_to(cached)

    (work / "input" / "reference.png").symlink_to(
        hf_hub_download(**config["reference"])
    )


if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "5",
        __doc__,
        prepare_adapter=prepare_assets,
        seed_nodes=("12",),
        seed_field="seed",
        save_node="14",
        output_prefix="image",
    )
