"""Edit a reference image with Flex2Conditioner and a predicted inpainting mask."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from tianyi.models.comfy_video import comfy_server, prepare_workspace, save_output
from tianyi.models.image_to_image import read_requests
from tianyi.models.rmbg2_masks.prepare import mask_path


def stage_inputs(directory, request, index):
    source = Path(request["image"])
    source_name = f"input-{index:03d}{source.suffix}"
    mask_name = f"mask-{index:03d}.png"
    shutil.copyfile(source, directory / source_name)
    with Image.open(mask_path(request)) as mask:
        selected = mask.convert("L")
        if request.get("edit_type") not in ("background", "add"):
            selected = ImageOps.invert(selected)
        selected.save(directory / mask_name)
    return source_name, mask_name


def main():
    requests = read_requests(__doc__)
    root = Path(__file__).resolve().parent
    config = json.loads((root / "config.json").read_text())
    graph = json.loads((root / "workflow.json").read_text())
    with TemporaryDirectory(prefix="flex2-") as temporary:
        work = Path(temporary)
        prepare_workspace(work, config["models"], custom_nodes=config["custom_nodes"])
        with comfy_server(work, config["server_args"]) as server:
            for index, request in enumerate(requests):
                source, mask = stage_inputs(work / "input", request, index)
                graph["11"]["inputs"]["image"] = source
                graph["12"]["inputs"]["image"] = mask
                graph["4"]["inputs"]["text"] = request["prompt"]
                graph["8"]["inputs"]["seed"] = request["seed"]
                graph["10"]["inputs"]["filename_prefix"] = f"edit-{index:03d}"
                save_output(server, work, graph, request["output"], save_node="10")


if __name__ == "__main__":
    main()
