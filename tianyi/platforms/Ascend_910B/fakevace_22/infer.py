"""Generate text-conditioned clips with both FakeVace2.2 denoisers."""

import json
from pathlib import Path

import torch

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.comfy_wan import render_video, wan_workspace


@torch.inference_mode()
def main():
    requests = read_requests(__doc__)
    root = Path(__file__).resolve().parents[3] / "models/fakevace_22"
    config = json.loads((root / "config.json").read_text())
    graph = json.loads((root / "workflow.json").read_text())
    inputs = {key: node["inputs"] for key, node in graph.items()}
    with wan_workspace(config, inputs["11"]["sampler_name"]) as (_, nodes):
        from comfy_extras.nodes_model_advanced import ModelSamplingSD3

        clip = nodes.CLIPLoader().load_clip(**inputs["1"])[0]
        vae = nodes.VAELoader().load_vae(**inputs["4"])
        encode = nodes.CLIPTextEncode().encode
        models = {"3": encode(clip, inputs["3"]["text"]), "4": vae}
        # Finish text encoding before loading the two FP16 denoisers.
        prompts = [encode(clip, row["prompt"]) for row in requests]
        for loader, shift in (("5", "7"), ("6", "8")):
            model = nodes.UNETLoader().load_unet(**inputs[loader])[0]
            models[shift] = ModelSamplingSD3().patch(model, inputs[shift]["shift"])

        for row, prompt in zip(requests, prompts, strict=True):
            models["2"] = prompt
            inputs["11"]["noise_seed"] = row["seed"]
            target = Path(row["output"])
            target.parent.mkdir(parents=True, exist_ok=True)
            render_video(graph, models, "16", target)


if __name__ == "__main__":
    main()
