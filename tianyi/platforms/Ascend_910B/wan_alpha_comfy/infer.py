"""Generate Wan-Alpha checkerboard previews and transparent frames."""

import json
from pathlib import Path

import torch

from tianyi.models.video_diffusion import read_requests
from tianyi.models.wan_alpha_comfy import infer
from tianyi.platforms.Ascend_910B.comfy_wan import wan_workspace


@torch.inference_mode()
def main():
    requests = read_requests(__doc__)
    root = Path(infer.__file__).parent
    config = json.loads((root / "config.json").read_text())
    graph = json.loads((root / "workflow.json").read_text())
    inputs = {key: node["inputs"] for key, node in graph.items()}
    with wan_workspace(config, inputs["3"]["sampler_name"], npu_solver=True) as (
        work,
        nodes,
    ):
        from comfy_extras.nodes_hunyuan import EmptyHunyuanLatentVideo
        from comfy_extras.nodes_model_advanced import ModelSamplingSD3

        from tianyi.models.wan_alpha_comfy.nodes.wan_alpha import (
            WanAlphaBase,
            WanAlphaDecode,
            WanAlphaSave,
        )

        clip = nodes.CLIPLoader().load_clip(**inputs["38"])[0]
        model = WanAlphaBase().load()[0]
        for key in ("59", "65"):
            model = nodes.LoraLoaderModelOnly().load_lora_model_only(
                **{**inputs[key], "model": model}
            )[0]
        model = ModelSamplingSD3().patch(model, inputs["48"]["shift"])[0]
        vaes = [nodes.VAELoader().load_vae(**inputs[key])[0] for key in ("39", "51")]
        encode = nodes.CLIPTextEncode().encode
        negative = encode(clip, inputs["7"]["text"])[0]
        for row in requests:
            positive = encode(clip, row["prompt"])[0]
            latent = EmptyHunyuanLatentVideo.execute(**inputs["40"])[0]
            args = dict(
                inputs["3"],
                model=model,
                seed=row["seed"],
                positive=positive,
                negative=negative,
                latent_image=latent,
            )
            samples = nodes.KSampler().sample(**args)[0]
            rgb, alpha = (WanAlphaDecode().decode(samples, vae)[0] for vae in vaes)
            result = WanAlphaSave().save(
                **dict(inputs["73"], images_rgb=rgb, images_alpha=alpha)
            )
            files = [
                work / "output" / item["subfolder"] / item["filename"]
                for item in result["ui"]["images"]
            ]
            target = Path(row["output"])
            target.parent.mkdir(parents=True, exist_ok=True)
            infer.export_video(files, target)
            for path in files:
                path.unlink()


if __name__ == "__main__":
    main()
