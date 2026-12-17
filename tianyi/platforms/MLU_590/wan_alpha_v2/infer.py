"""Generate RGBA frames and an RGB preview with Wan-Alpha v2 on MLU590."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download
from wan import WanT2V_dora_lightx2v
from wan.configs import WAN_CONFIGS
from wan.modules import model_dora_lightx2v

from tianyi.models.video_diffusion import read_requests
from tianyi.models.wan_alpha_native.infer import save_outputs
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.wan_alpha_v2.dit import prepare_dit

CONFIG = Path(__file__).resolve().parents[3] / "models/wan_alpha_v2/config.json"


def cross_attention(q, k, v, *, k_lens=None):
    # Text conditioning uses a fixed, padded sequence for all four steps.
    if k_lens is not None:
        raise ValueError("Wan-Alpha expects padded text embeddings")
    query, key, value = (t.bfloat16().transpose(1, 2) for t in (q, k, v))
    output = F.scaled_dot_product_attention(query, key, value)
    return output.transpose(1, 2).contiguous().to(q.dtype)


def load_pipeline(config):
    set_precision()
    model_dora_lightx2v.flash_attention = cross_attention
    target = config["target"]
    pipe = WanT2V_dora_lightx2v(
        config=WAN_CONFIGS["t2v-14B"],
        checkpoint_dir=snapshot_download(**config["base"]),
        vae_lora_checkpoint=hf_hub_download(**target, filename=config["decoder"]),
        lora_path=hf_hub_download(**target, filename=config["dora"]),
        lightx2v_path=hf_hub_download(**config["lightx2v"]),
        lora_ratio=1.0,
    )
    # Keep sequence padding identical to the four-way A100 split.
    pipe.sp_size = 4
    prepare_dit(pipe.model)
    return pipe


def main():
    requests = read_requests(__doc__)
    config = json.loads(CONFIG.read_text())
    pipe = load_pipeline(config)
    mask = config["gaussian_mask"]
    path = hf_hub_download(**config["target"], filename=mask["filename"])
    gaussian = torch.load(path, map_location="cpu", weights_only=True).to(
        pipe.device, dtype=torch.bfloat16
    )
    sampling = dict(config["sampling"], offload_model=True)
    for row in requests:
        video = pipe.generate_mask(
            mask["alpha_shift_mean"],
            gaussian,
            row["prompt"],
            seed=row["seed"],
            **sampling,
        )
        save_outputs(*video, output=Path(row["output"]), fps=config["fps"])


if __name__ == "__main__":
    main()
