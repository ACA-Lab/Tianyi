"""Generate flat-color animation with the native Wan2.1 pipeline on MLU590."""

import json
from copy import copy
from functools import partial
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.video_diffusion import read_requests
from tianyi.models.wan_flat_color_v2.infer import format_prompt
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.remade_wan_t2v import sdpa


def main():
    requests = read_requests(__doc__)
    from wan.configs import WAN_CONFIGS
    from wan.modules import model
    from wan.text2video import WanT2V
    from wan.utils.utils import cache_video

    from tianyi.models.remade_wan_t2v import merge_adapter

    torch.set_num_threads(4)
    set_precision()

    models = Path(__file__).resolve().parents[3] / "models"
    options = json.loads((models / "wan_flat_color_v2/config.json").read_text())
    checkpoint = json.loads((models / "remade_wan_t2v.json").read_text())
    base = snapshot_download(**checkpoint)
    adapter = hf_hub_download(**options["adapter"])

    config = copy(WAN_CONFIGS["t2v-14B"])
    config.param_dtype = torch.bfloat16
    config.t5_dtype = torch.bfloat16
    config.sample_fps = options["fps"]
    model.flash_attention = sdpa
    pipe = WanT2V(
        config,
        base,
        t5_cpu=True,
        model_transform=partial(merge_adapter, path=adapter, image_pairs=0),
    )
    for row in requests:
        with torch.inference_mode():
            video = pipe.generate(
                format_prompt(row["prompt"]),
                seed=row["seed"],
                **options["sampling"],
            )
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        if cache_video(video[None], str(output), fps=options["fps"], nrow=1) is None:
            raise RuntimeError(f"Wan failed to encode {output}")


if __name__ == "__main__":
    main()
