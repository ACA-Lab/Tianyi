"""Edit images with SpatialEdit-16B across two A100 GPUs."""

import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from peft import PeftModel
from PIL import Image
from src.config import load_config_class_from_pyfile
from src.models import load_dit, load_pipeline
from src.utils import _dynamic_resize_from_bucket, seed_everything

from tianyi.models.image_to_image import read_requests

AUTHOR_CONFIG = "/opt/tianyi/spatialedit/configs/spatialedit_base_config.py"


def load(config):
    weights = Path(snapshot_download(**config["model"]))
    qwen = snapshot_download(**config["text_encoder"])
    vae = hf_hub_download(**config["vae"])

    seed_everything(42)
    cfg = load_config_class_from_pyfile(AUTHOR_CONFIG)()
    cfg.use_lora = False
    cfg.training_mode = False
    cfg.use_fsdp_inference = False
    cfg.hsdp_shard_dim = 1
    cfg.dit_ckpt_type = "pt"
    cfg.dit_ckpt = str(weights / "CKPT_PT.pth")
    cfg.dit_arch_config["params"]["attn_backend"] = "torch_spda"
    cfg.vae_arch_config["params"] = {"pretrained": vae}
    cfg.text_encoder_arch_config["params"]["text_encoder_ckpt"] = qwen

    cpu = torch.device("cpu")
    dit = load_dit(cfg, device=cpu).requires_grad_(False).eval()
    dit = PeftModel.from_pretrained(dit, str(weights / "CKPT_CT_lora"))
    dit = dit.merge_and_unload().eval()
    return load_pipeline(cfg, dit, device=cpu), cfg.enable_denormalization


@torch.inference_mode()
def encode(pipeline, request, device, base_size, *, embeddings_device="cpu"):
    with Image.open(request["image"]) as source:
        image = _dynamic_resize_from_bucket(source.convert("RGB"), basesize=base_size)
    prompt, prompt_mask = pipeline.encode_prompt_multiple_images(
        prompt=[f"<|im_start|>user\n<image>\n{request['prompt']}<|im_end|>\n"],
        images=[image],
        device=device,
        max_sequence_length=1024,
    )
    negative, negative_mask = pipeline.encode_prompt_multiple_images(
        prompt=["<|im_start|>user\n<image>\n<|im_end|>\n"],
        images=[image],
        device=device,
        max_sequence_length=1024,
    )
    return image, {
        "prompt_embeds": prompt.to(embeddings_device),
        "prompt_embeds_mask": prompt_mask.to(embeddings_device),
        "negative_prompt_embeds": negative.to(embeddings_device),
        "negative_prompt_embeds_mask": negative_mask.to(embeddings_device),
    }


def place_denoiser(pipeline, device, *, second_device="cuda:1"):
    pipeline.vae.to(device)
    dit = pipeline.transformer
    for layer in (dit.img_in, dit.condition_embedder, dit.norm_out, dit.proj_out):
        layer.to(device)
    for index, block in enumerate(dit.double_blocks):
        block.to(device if index < 20 else second_device)


@torch.inference_mode()
def edit(pipeline, device, request, prepared, sampling, denormalize):
    image, embeddings = prepared
    width, height = image.size
    output = pipeline(
        prompt=None,
        negative_prompt=None,
        images=[image],
        height=height,
        width=width,
        generator=torch.Generator(device=device).manual_seed(request["seed"]),
        num_videos_per_prompt=1,
        output_type="pt",
        return_dict=False,
        enable_denormalization=denormalize,
        **embeddings,
        **sampling,
    )
    pixels = (output[0, -1, 0] * 255).to(torch.uint8).cpu()
    path = Path(request["output"])
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels.permute(1, 2, 0).numpy()).save(path)


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipeline, denormalize = load(config)
    device = torch.device("cuda:0")
    # Encode before placing the DiT so Qwen and the first 20 blocks do not share GPU 0.
    pipeline.text_encoder.to(device)
    prepared = [
        encode(pipeline, request, device, config["base_size"]) for request in requests
    ]
    pipeline.text_encoder.to("cpu")
    torch.cuda.empty_cache()
    place_denoiser(pipeline, device)
    for request, inputs in zip(requests, prepared, strict=True):
        edit(pipeline, device, request, inputs, config["sampling"], denormalize)


if __name__ == "__main__":
    main()
