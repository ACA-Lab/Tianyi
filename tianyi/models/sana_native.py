"""Run the native 1.6B SANA image checkpoints with the author's flow sampler."""

import json
from pathlib import Path

import pyrallis
from huggingface_hub import hf_hub_download, snapshot_download

from scripts import inference as source
from tianyi.models.native_gemma_diffusion import load_gemma, write_requests
from tianyi.models.video_diffusion import read_requests


def run(config_path, description, *, device="cuda"):
    requests = read_requests(description)
    settings = json.loads(config_path.read_text())
    yaml = Path(source.__file__).resolve().parents[1] / settings["model_config"]
    config = pyrallis.parse(
        config_class=source.SanaInference, config_path=yaml, args=[]
    )
    config.image_size = config.model.image_size
    config.step = settings["steps"]
    config.cfg_scale = settings["guidance"]
    source.latent_size = config.image_size // config.vae.vae_downsample_rate
    source.set_env(settings["load_seed"], source.latent_size)
    source.device = device
    source.vae_dtype = source.get_weight_dtype(config.vae.weight_dtype)
    source.vae = source.get_vae(
        config.vae.vae_type, snapshot_download(**settings["vae"]), device
    ).to(source.vae_dtype)
    source.tokenizer, source.text_encoder, source.null_caption_embs = load_gemma(
        settings["text_encoder"],
        "",
        config.text_encoder.model_max_length,
        device=device,
    )
    model = source.build_model(
        config.model.model,
        use_fp32_attention=config.model.get("fp32_attention", False),
        **source.model_init_config(config, latent_size=source.latent_size),
    ).to(device)
    state = source.find_model(hf_hub_download(**settings["checkpoint"]))["state_dict"]
    state.pop("pos_embed", None)
    model.load_state_dict(state, strict=False)
    model.eval().to(source.get_weight_dtype(config.model.mixed_precision))
    source.base_ratios = getattr(source, f"ASPECT_RATIO_{config.image_size}_TEST")
    source.flow_shift = config.scheduler.flow_shift
    source.pag_applied_layers = config.model.pag_applied_layers
    source.guidance_type = "classifier-free"
    write_requests(source, config, model, requests, config.pag_scale)
