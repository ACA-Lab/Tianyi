"""Generate images with rinna Japanese Stable Diffusion."""

from pathlib import Path

from safetensors.torch import load_file
from transformers import T5Tokenizer

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.stable_diffusion import load_pipeline as load_sd_pipeline
from tianyi.models.text_to_image import download_component, run_cli


def load_pipeline(config, device="cuda:0"):
    checkpoint = config["checkpoint"]
    tokens = download_component(
        checkpoint,
        "tokenizer",
        ["spiece.model", "special_tokens_map.json", "tokenizer_config.json"],
    )
    tokenizer = T5Tokenizer.from_pretrained(tokens, local_files_only=True)
    tokenizer.do_lower_case = True
    tokenizer.model_max_length = 77

    directory = download_component(
        checkpoint, "vae", ["config.json", "diffusion_pytorch_model.safetensors"]
    )
    vae = Float32Decoder.from_config(Float32Decoder.load_config(directory)).half()
    weights = load_file(directory / "diffusion_pytorch_model.safetensors")
    # The released VAE predates the Diffusers attention-projection names.
    projections = {
        "query": "to_q",
        "key": "to_k",
        "value": "to_v",
        "proj_attn": "to_out.0",
    }
    for key in list(weights):
        prefix, separator, projection = key.partition(".mid_block.attentions.0.")
        if separator:
            name, suffix = projection.split(".", 1)
            if name in projections:
                weights[f"{prefix}{separator}{projections[name]}.{suffix}"] = (
                    weights.pop(key)
                )
    vae.load_state_dict(weights)
    vae.float()
    vae.register_to_config(force_upcast=False)
    return load_sd_pipeline(config, device=device, tokenizer=tokenizer, vae=vae)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
