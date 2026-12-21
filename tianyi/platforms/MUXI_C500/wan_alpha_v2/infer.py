"""Generate transparent video with the Wan-Alpha v2 Gaussian mask on MetaX C500."""

import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from wan import WanT2V_dora_lightx2v
from wan.configs import WAN_CONFIGS

from tianyi.models.video_diffusion import read_requests
from tianyi.models.wan_alpha_native.infer import (
    merged_checkpoint,
    prepare_weights,
    save_outputs,
)
from tianyi.models.wan_alpha_v2 import infer


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    prepare_weights(config)
    pipe = WanT2V_dora_lightx2v(
        config=WAN_CONFIGS["t2v-14B"],
        checkpoint_dir=snapshot_download(**config["base"], local_files_only=True),
        vae_lora_checkpoint=hf_hub_download(
            **config["target"], filename=config["decoder"], local_files_only=True
        ),
        merged_dit_path=str(merged_checkpoint(config)),
    )
    mask = config["gaussian_mask"]
    path = hf_hub_download(
        **config["target"], filename=mask["filename"], local_files_only=True
    )
    gaussian = torch.load(path, weights_only=True, map_location="cpu").to(
        pipe.device, dtype=torch.bfloat16
    )
    for row in requests:
        video = pipe.generate_mask(
            mask["alpha_shift_mean"],
            gaussian,
            row["prompt"],
            seed=row["seed"],
            **config["sampling"],
        )
        save_outputs(*video, output=Path(row["output"]), fps=config["fps"])


if __name__ == "__main__":
    main()
