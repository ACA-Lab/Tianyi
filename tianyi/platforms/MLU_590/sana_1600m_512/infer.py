"""Generate 512 × 512 images with the native Sana 1.6B sampler on MLU590."""

import json
import sys
from pathlib import Path

import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/sana_1600m_512/config.json"


def initial_latents(native, generator):
    # The native draw has advanced the MLU generator for this prompt.
    noise, _ = normal_noise(generator.initial_seed(), native.numel())
    return torch.from_numpy(noise).reshape_as(native).to(native)


@torch.no_grad()
def main():
    set_precision()
    sys.modules["xformers"] = None
    sys.modules["transformer_engine"] = None
    import pyrallis
    from huggingface_hub import hf_hub_download, snapshot_download

    from scripts import inference as source
    from tianyi.models.native_gemma_diffusion import load_gemma, write_requests
    from tianyi.models.video_diffusion import read_requests

    requests = read_requests(__doc__)
    settings = json.loads(CONFIG.read_text())
    yaml = Path(source.__file__).resolve().parents[1] / settings["model_config"]
    config = pyrallis.parse(
        config_class=source.SanaInference, config_path=yaml, args=[]
    )
    config.image_size = config.model.image_size
    config.step = settings["steps"]
    config.cfg_scale = settings["guidance"]
    source.device = "mlu"
    source.latent_size = config.image_size // config.vae.vae_downsample_rate
    source.set_env(settings["load_seed"], source.latent_size)
    source.align = initial_latents
    source.vae_dtype = source.get_weight_dtype(config.vae.weight_dtype)
    vae = snapshot_download(**settings["vae"])
    source.vae = source.get_vae(config.vae.vae_type, vae, source.device).to(
        source.vae_dtype
    )
    source.tokenizer, source.text_encoder, source.null_caption_embs = load_gemma(
        settings["text_encoder"],
        "",
        config.text_encoder.model_max_length,
        device=source.device,
    )
    model = source.build_model(
        config.model.model,
        use_fp32_attention=config.model.get("fp32_attention", False),
        **source.model_init_config(config, latent_size=source.latent_size),
    ).to(source.device)
    state = source.find_model(hf_hub_download(**settings["checkpoint"]))["state_dict"]
    state.pop("pos_embed", None)
    model.load_state_dict(state, strict=False)
    model.eval().to(source.get_weight_dtype(config.model.mixed_precision))
    source.base_ratios = getattr(source, f"ASPECT_RATIO_{config.image_size}_TEST")
    source.flow_shift = config.scheduler.flow_shift
    source.pag_applied_layers = config.model.pag_applied_layers
    source.guidance_type = "classifier-free"
    write_requests(source, config, model, requests, config.pag_scale)


if __name__ == "__main__":
    main()
