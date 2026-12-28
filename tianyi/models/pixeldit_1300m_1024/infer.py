"""Generate 1024-pixel RGB images with NVIDIA's PixelDiT-1300M."""

import json
from pathlib import Path

import pyrallis
import torch
from huggingface_hub import hf_hub_download
from t2i import inference as source

from tianyi.models.native_gemma_diffusion import load_gemma, write_requests
from tianyi.models.video_diffusion import read_requests


def main(*, device="cuda"):
    requests = read_requests(__doc__)
    settings = json.loads(Path(__file__).with_name("config.json").read_text())
    yaml = (
        Path(source.__file__).parent
        / "configs/PixelDiT_1024px_pixel_diffusion_stage3.yaml"
    )
    config = pyrallis.parse(
        config_class=source.PixelDiTInference, config_path=yaml, args=[]
    )
    config.image_size = config.model.image_size
    config.custom_height = config.custom_width = config.image_size
    config.step = settings["steps"]
    config.cfg_scale = settings["guidance"]
    config.negative_prompt = settings["negative_prompt"]
    source.set_env(config.seed, config.image_size)
    source.device = device
    source.latent_size = config.image_size
    source.flow_shift = config.scheduler.flow_shift
    source.guidance_type = "classifier-free"
    source.base_ratios = source.ASPECT_RATIO_1024_TEST
    source.tokenizer, source.text_encoder, source.null_caption_embs = load_gemma(
        settings["text_encoder"],
        config.negative_prompt,
        config.text_encoder.model_max_length,
        device=device,
    )
    model = source.build_model(
        config.model.model,
        use_fp32_attention=config.model.get("fp32_attention", False),
        **source.model_init_config(config, latent_size=config.image_size),
    ).to(device)
    state = torch.load(hf_hub_download(**settings["checkpoint"]), map_location="cpu")[
        "state_dict"
    ]
    state.pop("pos_embed", None)
    model.load_state_dict(state, strict=False)
    model.eval().to(torch.bfloat16)
    write_requests(source, config, model, requests)


if __name__ == "__main__":
    main()
