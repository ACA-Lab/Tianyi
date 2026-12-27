"""Generate Wan-Alpha RGBA clips on one Ascend 910B."""

import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.video_diffusion import read_requests
from tianyi.models.wan_alpha_native.infer import CONFIG, save_outputs
from tianyi.platforms.Ascend_910B.device import use_fp32


@torch.no_grad()
def main():
    requests = read_requests(__doc__)
    config = json.loads(CONFIG.read_text())
    use_fp32()
    from wan import WanT2V_dora_lightx2v
    from wan.configs import WAN_CONFIGS

    pipe = WanT2V_dora_lightx2v(
        config=WAN_CONFIGS["t2v-14B"],
        checkpoint_dir=snapshot_download(**config["base"]),
        vae_lora_checkpoint=hf_hub_download(
            **config["target"], filename=config["decoder"]
        ),
        lora_path=hf_hub_download(**config["target"], filename=config["dora"]),
        lora_ratio=1.0,
        lightx2v_path=hf_hub_download(**config["lightx2v"]),
    )
    for row in requests:
        video = pipe.generate(row["prompt"], seed=row["seed"], **config["sampling"])
        save_outputs(*video, output=Path(row["output"]), fps=config["fps"])


if __name__ == "__main__":
    main()
