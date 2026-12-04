"""Edit an image with the SDNQ UINT4 Qwen-Image-Edit-2511 checkpoint."""

import io
import json
import tarfile
from pathlib import Path
from urllib.request import urlopen, urlretrieve

from tianyi.models.comfy_video import run_image_workflow


def prepare_nodes(work, config):
    plugin = work / "custom_nodes" / "ComfyUI-SDNQ"
    package = plugin / "hqqsvd"
    package.mkdir(parents=True)
    for file in ("__init__.py", "loader.py"):
        urlretrieve(f"{config['sdnq_source']}/{file}", plugin / file)
    loader = plugin / "loader.py"
    loader.write_text(
        loader.read_text().replace(
            "from hqqsvd.linear import", "from .hqqsvd.linear import"
        )
    )

    with urlopen(config["hqqsvd_source"], timeout=60) as response:
        source = io.BytesIO(response.read())
    with tarfile.open(fileobj=source, mode="r:gz") as archive:
        for entry in archive:
            path = Path(entry.name)
            if entry.isfile() and path.parent.name == "hqqsvd" and path.suffix == ".py":
                (package / path.name).write_bytes(archive.extractfile(entry).read())

    paths_file = work / "paths.yaml"
    paths = json.loads(paths_file.read_text())
    paths["tianyi"]["custom_nodes"] = str(plugin.parent)
    paths_file.write_text(json.dumps(paths))


if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="4",
        prompt_node="6",
        prompt_key="prompt",
        seed_nodes=("11",),
        seed_field="seed",
        save_node="13",
        prepare_adapter=prepare_nodes,
    )
