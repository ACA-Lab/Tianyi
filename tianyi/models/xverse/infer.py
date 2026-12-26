"""Generate text-to-image samples with XVerse's native FLUX pipeline."""

import json
import os
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from inference_single_sample import generate_image
from src.flux.pipeline_tools import (
    CustomFluxPipeline,
    load_dit_lora,
    load_modulation_adapter,
)
from src.utils.data_utils import get_train_config
from src.utils.gpu_momory_utils import ForwardHookManager

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli

SOURCE = Path("/opt/tianyi/xverse/train/config/XVerse_config_demo.yaml")


def load_pipeline(config):
    bases = json.loads((Path(__file__).parents[1] / "lora_bases.json").read_text())
    os.environ["FLUX_MODEL_PATH"] = str(
        download_files(**bases["flux_1_dev"]["checkpoint"])
    )
    os.environ["CLIP_MODEL_PATH"] = snapshot_download(**config["vision_encoder"])
    weights = snapshot_download(**config["checkpoint"])

    torch.set_num_threads(4)
    dtype, device = torch.bfloat16, torch.device("cpu")
    settings = get_train_config(str(SOURCE))
    settings["model"].update(dit_quant="None", use_dit_lora=False)
    model = CustomFluxPipeline(settings, device, torch_dtype=dtype)

    settings = get_train_config(str(SOURCE))
    settings["model"]["dit_quant"] = "None"
    model.config = settings
    model.clear_modulation_adapters()
    model.pipe.unload_lora_weights()
    adapter = load_modulation_adapter(model, settings, dtype, device, weights)
    model.add_modulation_adapter(adapter)
    load_dit_lora(model, model.pipe, settings, dtype, device, weights)

    manager = ForwardHookManager(8 * 1024**3, False)
    for name in ("transformer", "text_encoder", "vae", "text_encoder_2", "clip_model"):
        setattr(model.pipe, name, manager.register(getattr(model.pipe, name)))
    for index, module in enumerate(model.pipe.modulation_adapters):
        model.pipe.modulation_adapters[index] = manager.register(module)
    return model, manager


@torch.no_grad()
def generate(pipeline, prompt, *, seed, device="cuda", **sampling):
    model, manager = pipeline
    return generate_image(
        model=model,
        prompt=prompt,
        seed=seed,
        indexs=[],
        num_images=1,
        device=torch.device(device),
        forward_hook_manager=manager,
        **sampling,
    )


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
