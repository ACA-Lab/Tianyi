"""Edit an image with the Realism Detailer Kontext LoRA."""

from functools import partial
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps
from safetensors.torch import load_file

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import edit, load_base


def apply_lora(pipe, lora):
    path = hf_hub_download(
        lora["repo_id"], filename=lora["weight_name"], revision=lora["revision"]
    )
    state = load_file(path, device="cpu")
    # Convert the unpaired final projection separately, using the archived Diffusers key mapping.
    down = state.pop("lora_unet_final_layer_linear.lora_down.weight")
    up = state.pop("lora_unet_final_layer_linear.lora_up.weight")
    converted = pipe.lora_state_dict(state)
    converted["proj_out.lora_A.weight"] = down
    converted["proj_out.lora_B.weight"] = up
    pipe.load_lora_weights(converted, adapter_name="detail")
    pipe.set_adapters(["detail"], adapter_weights=[1.0])


def load_pipeline(config):
    pipe = load_base()
    pipe.enable_model_cpu_offload()
    apply_lora(pipe, config["lora"])
    return pipe, config["prompt_prefix"]


def portrait_crop(image, size):
    return ImageOps.fit(
        image, size, method=Image.Resampling.LANCZOS, centering=(0.5, 0.25)
    )


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(edit, prepare_image=portrait_crop),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
