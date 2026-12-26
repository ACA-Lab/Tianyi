"""Use the MistoLine FLUX workflow with the shared PiDiNet conditions."""

import shutil
import subprocess
from pathlib import Path

from PIL import Image

from evaluation.geneval.prepare_pidinet import condition_path
from tianyi.models.mistoline_flux_dev import infer
from tianyi.platforms.MLU_590.precision import set_precision


def prepare_plugin(work, source):
    nodes = work / "custom_nodes" / "MistoControlNetFlux"
    shutil.copytree(infer.download_plugin(source), nodes)
    patch = Path(__file__).with_name("mistoline.patch")
    subprocess.run(
        ["patch", "--batch", "--fuzz=0", "-p1", "-i", patch], cwd=nodes, check=True
    )
    (work / "web").mkdir()


def prepare_edges(requests, directory, source):
    detector = None
    for index, request in enumerate(requests):
        with Image.open(request["image"]) as photo:
            image = photo.convert("RGB")
        path = condition_path(image)
        output = directory / f"edges-{index:03d}.png"
        if path.is_file():
            shutil.copyfile(path, output)
        else:
            if detector is None:
                detector = infer.load_detector(source, "mlu:0")
            infer.outline(detector, image).save(output)


if __name__ == "__main__":
    set_precision()
    infer.main(
        plugin=prepare_plugin,
        edges=prepare_edges,
        server_module=f"{__package__}.server",
        server_args=("--disable-dynamic-vram",),
    )
