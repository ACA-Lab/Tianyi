"""Generate videos with Wan2.1 VACE 14B Q6_K and CausVid on one 910B."""

import json
from pathlib import Path

import torch

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.comfy_wan import (
    load_transformer,
    render_video,
    wan_workspace,
)


@torch.inference_mode()
def main():
    requests = read_requests(__doc__)
    root = Path(__file__).resolve().parents[3] / "models/wan21_vace_q6_k"
    config = json.loads((root / "config.json").read_text())
    graph = json.loads((root / "workflow.json").read_text())
    inputs = {key: node["inputs"] for key, node in graph.items()}
    with wan_workspace(config, inputs["3"]["sampler_name"], npu_solver=True) as (
        _,
        nodes,
    ):
        from comfy_extras.nodes_model_advanced import ModelSamplingSD3

        clip = nodes.CLIPLoader().load_clip(**inputs["110"])[0]
        model = load_transformer(inputs["106"])[0]
        vae = nodes.VAELoader().load_vae(**inputs["105"])
        lora = nodes.LoraLoader().load_lora(
            **{**inputs["107"], "model": model, "clip": clip}
        )
        models = {
            "105": vae,
            "107": lora,
            "48": ModelSamplingSD3().patch(lora[0], inputs["48"]["shift"]),
            "7": nodes.CLIPTextEncode().encode(lora[1], inputs["7"]["text"]),
        }
        for row in requests:
            inputs["6"]["text"] = row["prompt"]
            inputs["3"]["seed"] = row["seed"]
            target = Path(row["output"])
            target.parent.mkdir(parents=True, exist_ok=True)
            render_video(graph, models, "114", target)


if __name__ == "__main__":
    main()
