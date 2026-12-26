"""Run the FLUX.1 Kontext workflows with CPU noise from PyTorch 2.6."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.comfy_video import prepare_workspace
from tianyi.models.image_to_image import read_requests
from tianyi.platforms.Ascend_910B.comfy_flux import configure_comfy, sampler_noise
from tianyi.platforms.Ascend_910B.comfy_klein import render
from tianyi.platforms.Ascend_910B.device import use_fp32


def main(name, loader, *, image, prompt, seed, save):
    requests = read_requests(__doc__)
    use_fp32()
    configure_comfy()
    import folder_paths
    import nodes
    from comfy_extras import (
        nodes_edit_model,
        nodes_flux,
        nodes_post_processing,
        nodes_sd3,
    )

    def lookup(kind):
        for module in (
            nodes,
            nodes_edit_model,
            nodes_flux,
            nodes_post_processing,
            nodes_sd3,
        ):
            if hasattr(module, kind):
                return getattr(module, kind)
        return nodes.NODE_CLASS_MAPPINGS[kind]

    model = Path(__file__).resolve().parents[2] / "models" / name
    config = json.loads((model / "config.json").read_text())
    graph = json.loads((model / "workflow.json").read_text())
    with TemporaryDirectory() as directory, sampler_noise():
        work = Path(directory)
        prepare_workspace(work, config["models"])
        for folder in (work / "models").iterdir():
            folder_paths.add_model_folder_path(
                folder.name, str(folder), is_default=True
            )
        models = loader(graph)
        for request in requests:
            source = Path(request["image"]).resolve()
            folder_paths.set_input_directory(str(source.parent))
            graph[image]["inputs"]["image"] = source.name
            graph[prompt]["inputs"]["text"] = (
                config.get("prompt_prefix", "") + request["prompt"]
            )
            graph[seed]["inputs"]["seed"] = request["seed"]
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            render(graph, lookup, models, save_node=save).save(output)
