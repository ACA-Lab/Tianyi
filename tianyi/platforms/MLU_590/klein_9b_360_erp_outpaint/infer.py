"""Outpaint a green 2048 × 1024 panoramic reference on MLU590."""

import json
import math
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import Flux2KleinPipeline
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from safetensors.torch import load_file
from transformers import Qwen2Tokenizer, Qwen3Config, Qwen3ForCausalLM

from tianyi.models.image_to_image import read_requests
from tianyi.platforms.MLU_590.precision import set_precision

from .weights import load_transformer, load_vae

TEMPLATE = (
    "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
)


def token_ids(tokenizer, prompt):
    ids = tokenizer(TEMPLATE.format(prompt)).input_ids
    if len(ids) > 512:
        raise ValueError("The panorama prompt exceeds 512 tokens")
    ids += [151643] * (512 - len(ids))
    length = ids.index(151643) if 151643 in ids else len(ids)
    return ids, [1] * length + [0] * (512 - length)


@torch.inference_mode()
def encode_prompts(base, checkpoint, prompts):
    tokenizer = Qwen2Tokenizer.from_pretrained(base / "tokenizer")
    encoder = Qwen3ForCausalLM.from_pretrained(
        None,
        state_dict=load_file(checkpoint),
        config=Qwen3Config.from_pretrained(base / "text_encoder"),
        dtype=torch.bfloat16,
    )
    # Comfy stores Qwen3 in BF16 but computes its hidden states in FP32.
    encoder.float().to("mlu:0")
    embeddings = {}
    for prompt in dict.fromkeys(prompts):
        ids, mask = token_ids(tokenizer, prompt)
        result = encoder.model(
            input_ids=torch.tensor([ids], device="mlu:0"),
            attention_mask=torch.tensor([mask], device="mlu:0"),
            position_ids=torch.arange(512, device="mlu:0").unsqueeze(0),
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        states = torch.stack([result.hidden_states[i] for i in (9, 18, 27)], dim=1)
        embeddings[prompt] = (
            states.movedim(1, 2).reshape(1, 512, 12288).to(torch.bfloat16)
        )
    return embeddings


def simple_schedule(steps):
    # Comfy's simple scheduler steps backwards through the shifted 10k grid.
    t = torch.arange(1, 10001) / 10000
    shift = math.exp(2.02)
    sigmas = shift / (shift + (1 / t - 1))
    indices = [-(1 + int(i * 10000 / steps)) for i in range(steps)]
    return F.pad(sigmas[indices], (0, 1))


def encode_reference(vae, path):
    with Image.open(path) as image:
        if image.size != (2048, 1024):
            raise ValueError("Expected a 2048 × 1024 equirectangular reference")
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    x = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).to("mlu:0")
    z = vae.encode((x * 2 - 1).to(torch.bfloat16)).latent_dist.mode()
    z = Flux2KleinPipeline._patchify_latents(z)
    return F.batch_norm(z, vae.bn.running_mean, vae.bn.running_var, eps=1e-4).float()


def sample(transformer, reference, positive, negative, seed, settings):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(
        reference.shape, generator=generator, device="cpu", dtype=torch.float32
    )
    sigmas = simple_schedule(settings["steps"]).to("mlu:0")
    x = sigmas[0] * noise.to("mlu:0") + (1 - sigmas[0]) * reference
    image_ids = torch.cat(
        [
            Flux2KleinPipeline._prepare_latent_ids(reference),
            Flux2KleinPipeline._prepare_image_ids([reference], scale=10),
        ],
        dim=1,
    ).to("mlu:0")
    text_ids = torch.zeros((1, 512, 4), device="mlu:0", dtype=torch.long)
    text_ids[0, :, 3] = torch.arange(512, device="mlu:0")
    packed = Flux2KleinPipeline._pack_latents(reference.to(torch.bfloat16))

    for sigma, next_sigma in zip(sigmas[:-1], sigmas[1:]):
        # ReferenceLatent appends the same reference to both guidance branches.
        hidden = torch.cat(
            [Flux2KleinPipeline._pack_latents(x.to(torch.bfloat16)), packed], dim=1
        )
        denoised = []
        for condition in (positive, negative):
            prediction = transformer(
                hidden_states=hidden,
                encoder_hidden_states=condition,
                timestep=sigma.reshape(1),
                img_ids=image_ids,
                txt_ids=text_ids,
                guidance=None,
                return_dict=False,
            )[0][:, : packed.shape[1]]
            prediction = prediction.transpose(1, 2).reshape_as(reference).float()
            denoised.append(x - prediction * sigma)
        guided = denoised[1] + (denoised[0] - denoised[1]) * settings["cfg"]
        x = x + (x - guided) / sigma * (next_sigma - sigma)
    return x


def decode(vae, sample):
    z = sample.to(torch.bfloat16)
    z = z * torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + 1e-4)
    z = z + vae.bn.running_mean.view(1, -1, 1, 1)
    image = vae.decode(Flux2KleinPipeline._unpatchify_latents(z), return_dict=False)[0]
    pixels = ((image.float() + 1) / 2).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((pixels * 255).astype(np.uint8))


def main():
    requests = read_requests(__doc__)
    set_precision(convolution_tf32=False)
    model = files("tianyi.models.klein_9b_360_erp_outpaint")
    config = json.loads((model / "config.json").read_text())
    graph = json.loads((model / "workflow.json").read_text())
    base_config = files("tianyi.models.flux2_klein_base_9b_fp8_edit") / "config.json"
    base = Path(
        snapshot_download(
            **json.loads(base_config.read_text())["base"],
            allow_patterns=[
                "tokenizer/*",
                "text_encoder/config.json",
                "transformer/config.json",
                "vae/config.json",
            ],
        )
    )
    checkpoints = {
        item["folder"]: hf_hub_download(
            repo_id=item["repo_id"],
            revision=item["revision"],
            filename=item["filename"],
        )
        for item in config["models"]
    }
    negative = graph["33"]["inputs"]["text"]
    prompts = [row["prompt"] for row in requests] + [negative]
    embeddings = encode_prompts(base, checkpoints["text_encoders"], prompts)
    torch.mlu.empty_cache()
    transformer = load_transformer(
        checkpoints["diffusion_models"],
        checkpoints["loras"],
        json.loads((base / "transformer/config.json").read_text()),
        graph["63"]["inputs"]["strength_model"],
    )
    vae = load_vae(
        checkpoints["vae"], json.loads((base / "vae/config.json").read_text())
    )
    with torch.inference_mode():
        for row in requests:
            reference = encode_reference(vae, row["image"])
            result = sample(
                transformer,
                reference,
                embeddings[row["prompt"]],
                embeddings[negative],
                row["seed"],
                graph["31"]["inputs"],
            )
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            decode(vae, result).save(output)


if __name__ == "__main__":
    main()
