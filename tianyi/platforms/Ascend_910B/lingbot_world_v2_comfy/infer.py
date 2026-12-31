"""Run the LingBot World V2 camera workflow on one NPU."""

import json
from pathlib import Path

import torch

from tianyi.models.comfy_video import image_requests
from tianyi.platforms.Ascend_910B.comfy_klein import execute_graph
from tianyi.platforms.Ascend_910B.comfy_wan import (
    rgb_image,
    save_animation,
    save_video,
    wan_workspace,
)


def load_encoder(settings):
    from gguf_nodes.dequant import dequantize_tensor, is_quantized
    from gguf_nodes.nodes import CLIPLoaderGGUF

    (clip,) = CLIPLoaderGGUF().load_clip(**settings)
    # Expand the Q4_K and Q5_K matrices on CPU before ComfyUI moves UMT5.
    for layer in clip.cond_stage_model.modules():
        for key, weight in list(layer.named_parameters(recurse=False)):
            if is_quantized(weight):
                value = dequantize_tensor(weight.cpu()).as_subclass(torch.Tensor)
                setattr(layer, key, torch.nn.Parameter(value, requires_grad=False))
    return clip


@torch.inference_mode()
def main():
    requests = image_requests(__doc__)
    root = Path(__file__).resolve().parents[3] / "models" / "lingbot_world_v2_comfy"
    config = json.loads((root / "config.json").read_text())
    graph = json.loads((root / "workflow.json").read_text())
    with wan_workspace(config, disable_hf32=False) as (work, nodes):
        from ComfyUI_Rebels_LingBotWorld import lbworld_nodes

        def lookup(name):
            if name in lbworld_nodes.NODE_CLASS_MAPPINGS:
                return lbworld_nodes.NODE_CLASS_MAPPINGS[name]
            return getattr(nodes, name)

        models = {"1": (load_encoder(graph["1"]["inputs"]),)}
        for row in requests:
            rgb_image(row, graph, models)
            graph["2"]["inputs"]["text"] = row["prompt"]
            graph["7"]["inputs"].update(seed=row["seed"], prompt_text=row["prompt"])
            frames = execute_graph(
                graph, lookup, models, save_node="8", cache_keys=("5",)
            )
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            save_animation(
                frames, graph["8"]["inputs"], work / "output", save_video, output
            )


if __name__ == "__main__":
    main()
