"""Generate images with the Pixel Art LoRA on FLUX.2 Klein 4B."""

from pathlib import Path

import torch
from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


class Float32KleinDecoder(AutoencoderKLFlux2):
    def decode(self, z, *args, **kwargs):
        return super().decode(z.float(), *args, **kwargs)


@torch.no_grad()
def load_pipeline(config, *, device="cuda"):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    base = download_files(**config["checkpoint"])
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    vae = Float32KleinDecoder.from_pretrained(base, subfolder="vae", **options)
    pipe = Flux2KleinPipeline.from_pretrained(base, vae=vae, **options)
    adapter = load_file(hf_hub_download(**config["lora"]))
    for key, down in adapter.items():
        if key.endswith(".lora_A.weight"):
            name = key.removesuffix(".lora_A.weight")
            weight = pipe.transformer.get_submodule(name).weight
            up = adapter[name + ".lora_B.weight"]
            delta = up.float() @ down.float()
            weight.copy_(weight.float() + delta.reshape_as(weight))
    pipe.to(device)
    vae.float()
    vae.register_to_config(force_upcast=False)
    return pipe


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
