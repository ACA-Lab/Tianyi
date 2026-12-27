"""Animate a side-by-side MAGREF reference with the Wan2.1 Q6_K checkpoint."""

import json
from pathlib import Path

import torch
from PIL import Image

from tianyi.models.comfy_video import image_requests
from tianyi.models.magref_wan21_i2v_q6_k import infer
from tianyi.platforms.Ascend_910B.comfy_wan import (
    load_transformer,
    render_video,
    wan_workspace,
)


@torch.inference_mode()
def main():
    requests = image_requests(__doc__)
    root = Path(infer.__file__).parent
    config = json.loads((root / "config.json").read_text())
    graph = json.loads((root / "workflow.json").read_text())
    inputs = {key: node["inputs"] for key, node in graph.items()}
    with wan_workspace(config, inputs["9"]["sampler_name"]) as (work, nodes):
        import folder_paths
        from comfy_extras.nodes_model_advanced import ModelSamplingSD3

        folder_paths.set_input_directory(str(work / "input"))
        clip = nodes.CLIPLoader().load_clip(**inputs["2"])[0]
        model = load_transformer(inputs["1"])[0]
        vae = nodes.VAELoader().load_vae(**inputs["3"])
        vision = nodes.CLIPVisionLoader().load_clip(**inputs["12"])
        adapter = nodes.LoraLoader().load_lora(
            **{**inputs["15"], "model": model, "clip": clip}
        )
        models = {
            "3": vae,
            "6": nodes.CLIPTextEncode().encode(adapter[1], inputs["6"]["text"]),
            "8": ModelSamplingSD3().patch(adapter[0], inputs["8"]["shift"]),
            "12": vision,
            "15": adapter,
        }
        for request in requests:
            with Image.open(request["image"]) as source:
                reference = infer.pack_reference(source.convert("RGB"), request)
            reference.save(work / "input" / inputs["4"]["image"])
            inputs["5"]["text"] = request["prompt"]
            inputs["9"]["seed"] = request["seed"]
            target = Path(request["output"])
            target.parent.mkdir(parents=True, exist_ok=True)
            render_video(graph, models, "16", target)


if __name__ == "__main__":
    main()
