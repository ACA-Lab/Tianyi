"""Upscale each image in a PiD manifest by 4× on one Ascend 910B."""

from types import SimpleNamespace

import torch
from huggingface_hub import snapshot_download
from pid._src.configs.common.defaults.net import PID_SR4X
from pid._src.configs.pid.experiment_2k.shared_config import _common_model_overrides
from pid._src.inference.inference_utils import (
    load_input_image,
    load_samples,
    save_image,
)
from pid._src.networks.pid_net import PidNet
from pid._src.tokenizers.flux_vae import AutoEncoder
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from tianyi.models.pid_flux_2k.infer import download_weights, main
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise

SETTINGS = _common_model_overrides(state_ch=16)


def load_models(device):
    checkpoint, vae_path = download_weights()
    net = PidNet(**PID_SR4X)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    net.load_state_dict(
        {key.removeprefix("net."): value for key, value in weights.items()}
    )
    vae = AutoEncoder()
    vae.load_state_dict(load_file(vae_path))
    return net.eval().to(device), vae.eval().to(device, dtype=torch.bfloat16)


def encode_captions(prompts, device):
    gemma = snapshot_download(
        "Efficient-Large-Model/gemma-2-2b-it",
        revision="569d9809d0c8b6722d4d31b5a77a2ec7a400650a",
        allow_patterns=["*.json", "*.safetensors", "tokenizer.model"],
    )
    tokenizer = AutoTokenizer.from_pretrained(gemma, padding_side="right")
    encoder = (
        AutoModelForCausalLM.from_pretrained(
            gemma, dtype=torch.bfloat16, attn_implementation="eager"
        )
        .get_decoder()
        .eval()
        .to(device)
    )
    prefix = "\n".join(SETTINGS["chi_prompt"])
    length = PID_SR4X["txt_max_length"]
    embeddings = {}
    for prompt in dict.fromkeys(prompts):
        tokens = tokenizer(
            [prefix + prompt],
            max_length=len(tokenizer.encode(prefix)) + length - 2,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(device)
        hidden = encoder(tokens.input_ids, tokens.attention_mask)[0]
        embeddings[prompt] = torch.cat(
            (hidden[:, :1], hidden[:, 1 - length :]), dim=1
        ).float()
    return embeddings


def sample(net, vae, caption, image, seed):
    device = caption.device
    latent = vae.encode(image.to(device, dtype=torch.bfloat16)).float()
    sigma = torch.zeros(1, device=device)
    noise = PhiloxNoise(seed)
    height, width = image.shape[-2:]
    x = noise((1, 3, 4 * height, 4 * width), device=device, dtype=torch.float32)
    times = torch.tensor(SETTINGS["student_t_list"], dtype=torch.float32)
    for t, next_t in zip(times, times[1:]):
        with torch.autocast("npu", dtype=torch.bfloat16):
            velocity = net(
                x,
                (t * 1000).reshape(1).to(device),
                caption,
                lq_video_or_image=None,
                lq_latent=latent,
                degrade_sigma=sigma,
            )
        # PiD converts velocity to clean pixels in float64, unavailable on the NPU.
        x = (x.cpu().double() - t.double() * velocity.cpu().double()).to(x)
        if next_t > 0:
            weight = next_t.reshape(1, 1, 1, 1).to(device)
            x = (1 - weight) * x + weight * noise.like(x)
    return x[0].cpu().clamp(-1, 1)


@torch.no_grad()
def upscale_manifest(manifest, output):
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = True
    torch.npu.conv.allow_hf32 = True
    torch.manual_seed(42)
    device = torch.device("npu:0")
    samples = load_samples(SimpleNamespace(manifest=manifest))
    if any(not prompt for _, prompt in samples):
        raise ValueError("Each PiD manifest entry needs a prompt")
    net, vae = load_models(device)
    captions = encode_captions((prompt for _, prompt in samples), device)
    output.mkdir(parents=True, exist_ok=True)
    for index, (name, prompt) in enumerate(samples):
        path = manifest.parent / name
        image = load_input_image(path)
        prediction = sample(net, vae, captions[prompt], image, 42 + index)
        save_image(prediction, str(output / f"{index:08d}_{path.stem}.png"))
    return output


if __name__ == "__main__":
    main(upscale_manifest)
