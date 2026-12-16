"""Colorize a line drawing using three reference images."""

import inspect
from pathlib import Path
from types import SimpleNamespace

import cobra_native
import torch
from cobra_utils.utils import MultiHiddenResNetModel, get_pixart_config, init_causal_dit
from diffusers import (
    AutoencoderKL,
    CausalSparseDiTControlModel,
    CausalSparseDiTModel,
    CobraPixArtAlphaPipeline,
    DPMSolverMultistepScheduler,
    PixArtTransformer2DModel,
)
from huggingface_hub import snapshot_download
from peft import LoraConfig
from PIL import Image
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from tianyi.models.image_to_image import run_cli

TARGETS = [
    "to_k",
    "to_q",
    "to_v",
    "to_out.0",
    "proj_in",
    "proj_out",
    "ff.net.0.proj",
    "ff.net.2",
    "proj",
    "linear",
    "linear_1",
    "linear_2",
]


def pixart_kwargs(cls):
    parameters = inspect.signature(cls).parameters
    return {
        key: value for key, value in get_pixart_config().items() if key in parameters
    }


def load_state(model, path, *, strict=True):
    return model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True), strict=strict
    )


def load_pipeline(config, *, device="cuda"):
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    base = Path(snapshot_download(**config["pixart"]))
    local = {"local_files_only": True, "torch_dtype": torch.float32}
    original = PixArtTransformer2DModel.from_pretrained(base / "transformer", **local)
    transformer = init_causal_dit(
        CausalSparseDiTModel(**pixart_kwargs(CausalSparseDiTModel)), original
    )
    del original

    transformer.add_adapter(
        LoraConfig(
            r=128, lora_alpha=128, init_lora_weights="gaussian", target_modules=TARGETS
        )
    )
    status = load_state(
        transformer, checkpoint / "line_ckpt/transformer_lora_pos.bin", strict=False
    )
    if status.unexpected_keys or any(".lora_" in key for key in status.missing_keys):
        raise ValueError(
            "The Cobra line LoRA does not match the active transformer adapter"
        )

    control = CausalSparseDiTControlModel(
        cond_chanels=9, **pixart_kwargs(CausalSparseDiTControlModel)
    )
    load_state(control, checkpoint / "line_ckpt/controlnet.bin")
    resnet = MultiHiddenResNetModel([128, 128, 256, 512, 512], 5)
    load_state(resnet, checkpoint / "line_GSRP/MultiResNetModel.bin")
    pipe = CobraPixArtAlphaPipeline(
        vae=AutoencoderKL.from_pretrained(base / "vae", **local),
        transformer=transformer,
        controlnet=control,
        scheduler=DPMSolverMultistepScheduler.from_pretrained(
            base / "scheduler", local_files_only=True
        ),
    ).to(device, dtype=torch.float16)
    cobra_native.pipeline = pipe
    cobra_native.image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        checkpoint / "image_encoder", **local
    ).to(device)
    cobra_native.image_processor = CLIPImageProcessor()
    cobra_native.MultiResNetModel = resnet.to(device, dtype=torch.float16)
    return cobra_native.colorize_image


def colorize(generate, request, sampling):
    line_path, *references = request["image"]
    with Image.open(line_path) as source:
        line = source.convert("RGB")
    image, *_ = generate(
        line,
        [SimpleNamespace(name=path) for path in references],
        line.size,
        request["seed"],
        **sampling,
        hint_mask=Image.new("RGB", line.size),
        hint_color=line,
        query_image_origin=line,
        extracted_image_ori=line,
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        colorize,
        Path(__file__).with_name("config.json"),
        __doc__,
        image_count=4,
        prompt_required=False,
    )
