"""Generate a brick animation with Remade Lego on one MLU590."""

import json
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.remade_wan_t2v import MODELS, initial_noise, sdpa
from tianyi.platforms.MLU_590.wan_fp32_autocast import install


def main():
    requests = read_requests(__doc__)
    for backend in ("deepspeed", "transformer_engine", "xformers", "flash_attn"):
        sys.modules[backend] = None
    torch.set_num_threads(4)
    set_precision()
    install()

    from wan.configs import WAN_CONFIGS
    from wan.modules import model
    from wan.text2video import WanT2V
    from wan.utils.utils import cache_video

    from tianyi.models.remade_wan_t2v import merge_adapter

    options = json.loads((MODELS / "remade_lego/config.json").read_text())
    checkpoint = json.loads((MODELS / "remade_wan_t2v.json").read_text())
    base = snapshot_download(**checkpoint)
    adapter = hf_hub_download(**options["adapter"])

    def attach_adapter(dit):
        # Round once, after adding the LoRA delta to the FP32 checkpoint.
        merge_adapter(dit, adapter, options["image_pairs"])
        dit.to(torch.bfloat16)

    model.flash_attention = sdpa
    pipe = WanT2V(
        WAN_CONFIGS["t2v-14B"], base, t5_cpu=True, model_transform=attach_adapter
    )
    encode = pipe.text_encoder
    negative_prompt = [pipe.sample_neg_prompt]
    negative = encode(negative_prompt, torch.device("cpu"))

    def encode_prompt(prompts, target):
        return negative if prompts == negative_prompt else encode(prompts, target)

    pipe.text_encoder = encode_prompt
    for row in requests:
        with torch.inference_mode(), initial_noise():
            video = pipe.generate(
                row["prompt"], seed=row["seed"], **options["sampling"]
            )
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        if cache_video(video[None], str(output), fps=options["fps"], nrow=1) is None:
            raise RuntimeError(f"Wan failed to encode {output}")


if __name__ == "__main__":
    main()
