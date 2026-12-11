"""Generate images with EimisSemiRealistic v1.0 on MLU590."""

from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/eimis_semi_realistic/config.json"


def load_pipeline(config):
    from diffusers import PNDMScheduler, StableDiffusionPipeline
    from huggingface_hub import hf_hub_download
    from transformers import CLIPTextModel, CLIPTokenizer

    from tianyi.models.stable_diffusion import sd15_config_directory
    from tianyi.models.text_to_image import download_component

    torch.set_num_threads(4)
    set_precision()
    base = sd15_config_directory()
    checkpoint = hf_hub_download(**config["checkpoint"])
    original = hf_hub_download(**config["original_config"])
    clip = config["clip"]
    text = download_component(
        clip, "text_encoder", ["config.json", "model.safetensors"]
    )
    tokens = download_component(
        clip,
        "tokenizer",
        [
            "vocab.json",
            "merges.txt",
            "special_tokens_map.json",
            "tokenizer_config.json",
        ],
    )
    scheduler = PNDMScheduler.from_pretrained(
        base, subfolder="scheduler", local_files_only=True
    )
    return StableDiffusionPipeline.from_single_file(
        checkpoint,
        config=base,
        original_config=original,
        text_encoder=CLIPTextModel.from_pretrained(
            text, torch_dtype=torch.float16, local_files_only=True
        ),
        tokenizer=CLIPTokenizer.from_pretrained(tokens, local_files_only=True),
        scheduler=scheduler,
        torch_dtype=torch.float16,
        safety_checker=None,
        feature_extractor=None,
        local_files_only=True,
    ).to("mlu:0")


@torch.inference_mode()
def generate(pipe, prompt, *, seed, **sampling):
    noise = normal_noise(seed % 2**64, 0, 16_384).astype("<f2").reshape(1, 4, 64, 64)
    latents = torch.from_numpy(noise).to("mlu:0")
    return pipe(prompt=prompt, latents=latents, **sampling).images[0]


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__, generate=generate)
