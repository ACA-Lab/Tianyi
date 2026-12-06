"""Generate images with rinna Japanese Stable Diffusion."""

from pathlib import Path

from safetensors.torch import load_file
from transformers import T5Tokenizer

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.stable_diffusion import load_pipeline as load_sd_pipeline
from tianyi.models.text_to_image import download_component, run_cli


def load_tokenizer(directory):
    tokenizer = T5Tokenizer.from_pretrained(directory, local_files_only=True)
    tokenizer.do_lower_case = True
    tokenizer.model_max_length = 77
    return tokenizer


def load_vae(directory, *, expected_renames=None):
    vae = Float32Decoder.from_config(Float32Decoder.load_config(directory)).half()
    weights = load_file(directory / "diffusion_pytorch_model.safetensors")
    # The released VAE predates the Diffusers attention-projection names.
    projections = {
        "query": "to_q",
        "key": "to_k",
        "value": "to_v",
        "proj_attn": "to_out.0",
    }
    renamed = 0
    for key in list(weights):
        prefix, separator, projection = key.partition(".mid_block.attentions.0.")
        if separator:
            name, suffix = projection.split(".", 1)
            if name in projections:
                renamed += 1
                weights[f"{prefix}{separator}{projections[name]}.{suffix}"] = (
                    weights.pop(key)
                )
    if expected_renames is not None and renamed != expected_renames:
        raise ValueError(
            f"Expected {expected_renames} legacy VAE keys, found {renamed}"
        )
    vae.load_state_dict(weights, strict=True)
    return vae


def load_pipeline(config):
    checkpoint = config["checkpoint"]
    tokens = download_component(
        checkpoint,
        "tokenizer",
        ["spiece.model", "special_tokens_map.json", "tokenizer_config.json"],
    )
    tokenizer = load_tokenizer(tokens)
    directory = download_component(
        checkpoint, "vae", ["config.json", "diffusion_pytorch_model.safetensors"]
    )
    vae = load_vae(directory)
    vae.float()
    vae.register_to_config(force_upcast=False)
    return load_sd_pipeline(config, tokenizer=tokenizer, vae=vae)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
