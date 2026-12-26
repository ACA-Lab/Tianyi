"""Generate transparent Wan-Alpha videos and gray previews on MetaX C500."""

import json
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from wan import WanT2V_dora_lightx2v
from wan.configs import WAN_CONFIGS

from tianyi.models.video_diffusion import read_requests
from tianyi.models.wan_alpha_native.infer import (
    CONFIG,
    merged_checkpoint,
    prepare_weights,
    save_outputs,
)


def main():
    requests = read_requests(__doc__)
    config = json.loads(CONFIG.read_text())
    prepare_weights(config)
    pipe = WanT2V_dora_lightx2v(
        config=WAN_CONFIGS["t2v-14B"],
        checkpoint_dir=snapshot_download(**config["base"], local_files_only=True),
        vae_lora_checkpoint=hf_hub_download(
            **config["target"], filename=config["decoder"], local_files_only=True
        ),
        merged_dit_path=str(merged_checkpoint(config)),
    )
    for row in requests:
        video = pipe.generate(row["prompt"], seed=row["seed"], **config["sampling"])
        save_outputs(*video, output=Path(row["output"]), fps=config["fps"])


if __name__ == "__main__":
    main()
