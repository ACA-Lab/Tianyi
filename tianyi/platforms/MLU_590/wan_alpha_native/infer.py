"""Generate Wan-Alpha RGBA frames and a gray-background preview on MLU590."""

import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from wan import WanT2V_dora_lightx2v
from wan.configs import WAN_CONFIGS

from tianyi.models.video_diffusion import read_requests
from tianyi.models.wan_alpha_native.infer import CONFIG, save_outputs
from tianyi.platforms.MLU_590.wan_alpha_native.precision import use_bf16_weights


def load_pipeline(config):
    torch.mlu.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    pipe = WanT2V_dora_lightx2v(
        config=WAN_CONFIGS["t2v-14B"],
        checkpoint_dir=snapshot_download(**config["base"]),
        vae_lora_checkpoint=hf_hub_download(
            **config["target"], filename=config["decoder"]
        ),
        lora_path=hf_hub_download(**config["target"], filename=config["dora"]),
        lightx2v_path=hf_hub_download(**config["lightx2v"]),
        lora_ratio=1.0,
        device_id=0,
        rank=0,
        t5_fsdp=False,
        dit_fsdp=False,
        use_usp=False,
        t5_cpu=False,
    )
    # Pad to the same sequence length as the four-way A100 run.
    pipe.sp_size = 4
    use_bf16_weights(pipe.model)
    return pipe


def main():
    requests = read_requests(__doc__)
    config = json.loads(CONFIG.read_text())
    pipe = load_pipeline(config)
    for row in requests:
        video = pipe.generate(row["prompt"], seed=row["seed"], **config["sampling"])
        save_outputs(*video, output=Path(row["output"]), fps=config["fps"])


if __name__ == "__main__":
    main()
