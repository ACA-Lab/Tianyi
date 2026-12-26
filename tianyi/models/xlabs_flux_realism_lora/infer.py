"""Generate an image with the XLabs Realism LoRA and native FLUX sampler."""

import json
import os
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5Tokenizer

from tianyi.models.modelscope_files import download_files
from tianyi.models.video_diffusion import read_requests
from tianyi.models.xlabs_controlnet.model import TextEncoder


def load_models(config, device=None):
    checkpoint = hf_hub_download(**config["lora"])
    t5_dir = snapshot_download(**config["t5"])
    clip_dir = download_files(**config["clip"])
    flat = download_files(**config["base"])
    # XLabs reads the flat checkpoint paths when its model configuration is imported.
    os.environ["FLUX_DEV"] = str(flat / "flux1-dev.safetensors")
    os.environ["AE"] = str(flat / "ae.safetensors")
    from src.flux.modules.layers import DoubleStreamBlockLoraProcessor
    from src.flux.util import load_ae, load_flow_model, load_safetensors

    options = {"local_files_only": True, "torch_dtype": torch.bfloat16}
    t5 = TextEncoder(
        T5Tokenizer.from_pretrained(t5_dir, local_files_only=True, max_length=512),
        T5EncoderModel.from_pretrained(t5_dir, **options),
        512,
        "last_hidden_state",
    ).to(device or "cuda")
    clip = TextEncoder(
        CLIPTokenizer.from_pretrained(
            clip_dir / "tokenizer", local_files_only=True, max_length=77
        ),
        CLIPTextModel.from_pretrained(clip_dir / "text_encoder", **options),
        77,
        "pooler_output",
    ).to(device or "cuda")
    model = load_flow_model("flux-dev", device="cpu")
    autoencoder = load_ae("flux-dev", device="cpu")
    state = load_safetensors(checkpoint)
    processors = {}
    for name in model.attn_processors:
        prefix = name + "."
        processor = DoubleStreamBlockLoraProcessor(dim=3072, rank=config["rank"])
        processor.load_state_dict(
            {
                key[len(prefix) :]: value
                for key, value in state.items()
                if key.startswith(prefix)
            },
            strict=True,
        )
        processors[name] = processor
    model.set_attn_processor(processors)
    if device is not None:
        model.to(device)
        autoencoder.to(device)
    return model, autoencoder, t5, clip


@torch.inference_mode()
def generate(
    model,
    autoencoder,
    t5,
    clip,
    prompt,
    seed,
    width,
    height,
    num_steps,
    guidance,
    *,
    device=None,
    noise=None,
):
    from src.flux.sampling import denoise, get_noise, get_schedule, prepare, unpack

    if noise is None:
        torch.manual_seed(seed)
        noise = get_noise
    latent = noise(
        1,
        height,
        width,
        device=device or torch.device("cuda"),
        dtype=torch.bfloat16,
        seed=seed,
    )
    timesteps = get_schedule(
        num_steps, latent.shape[-1] * latent.shape[-2] // (16 * 16), shift=True
    )
    if device is None:
        t5.cuda()
        clip.cuda()
    condition = prepare(t5=t5, clip=clip, img=latent, prompt=prompt)
    if device is None:
        t5.cpu()
        clip.cpu()
        torch.cuda.empty_cache()
        model.cuda()
    sampled = denoise(model, **condition, timesteps=timesteps, guidance=guidance)
    if device is None:
        model.cpu()
        torch.cuda.empty_cache()
        autoencoder.decoder.cuda()
    image = autoencoder.decode(unpack(sampled.float(), height, width))[-1]
    pixels = (127.5 * (image.clamp(-1, 1).permute(1, 2, 0) + 1)).cpu().byte().numpy()
    return Image.fromarray(pixels)


def main(device=None, noise=None):
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    models = load_models(config, device)
    for request in requests:
        image = generate(
            *models,
            request["prompt"],
            request["seed"],
            device=device,
            noise=noise,
            **config["sampling"],
        )
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)


if __name__ == "__main__":
    main()
