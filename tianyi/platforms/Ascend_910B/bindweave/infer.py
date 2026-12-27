"""Generate a BindWeave video from a reference image on Ascend 910B."""

import gc
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from tianyi.models.bindweave import infer
from tianyi.models.comfy_video import prepare_workspace
from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.comfy_klein import render_frames
from tianyi.platforms.Ascend_910B.comfy_wan import save_animation, save_video
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_nodes(work):
    import folder_paths

    folder_paths.set_input_directory(str(work / "input"))
    folder_paths.set_output_directory(str(work / "output"))
    for folder in (work / "models").iterdir():
        folder_paths.add_model_folder_path(folder.name, str(folder), is_default=True)

    import nodes
    from WanVideoWrapper import nodes as video
    from WanVideoWrapper import nodes_model_loading, nodes_sampler

    from tianyi.models.bindweave.custom_nodes import load_qwen_feature

    classes = {}
    for module in (nodes, video, nodes_model_loading, nodes_sampler, load_qwen_feature):
        classes.update(module.NODE_CLASS_MAPPINGS)
    return classes


@torch.inference_mode()
def main():
    requests = read_requests(__doc__, image_conditioned=True)
    use_fp32()
    root = Path(infer.__file__).parent
    config = json.loads((root / "config.json").read_text())
    graph = json.loads((root / "workflow.json").read_text())
    video = graph["6"]["inputs"]
    with TemporaryDirectory(prefix="bindweave-") as tmp:
        work = Path(tmp)
        prepare_workspace(work, config["models"])
        infer.save_features(
            work / "input",
            requests,
            graph["11"]["inputs"]["text"],
            config["qwen"],
            (video["width"], video["height"]),
            device="npu:0",
        )
        gc.collect()
        torch.npu.empty_cache()
        nodes = load_nodes(work)
        models = {}
        for index, request in enumerate(requests):
            infer.set_inputs(graph, request, index)
            frames = render_frames(
                graph,
                nodes.__getitem__,
                models,
                save_node="17",
                cache_keys=("1", "2", "3", "9", "11", "13", "14"),
            )
            target = Path(request["output"])
            target.parent.mkdir(parents=True, exist_ok=True)
            save_animation(
                frames, graph["17"]["inputs"], work / "output", save_video, target
            )
            del frames
            gc.collect()
            torch.npu.empty_cache()


if __name__ == "__main__":
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    os.environ["XFORMERS_DISABLED"] = "1"
    main()
