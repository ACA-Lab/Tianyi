"""Generate an ImageNet class image with the SiT-ReDi XL/2 Euler SDE sampler."""

import torch
from diffusers import AutoencoderKL
from huggingface_hub import hf_hub_download
from models import SiT_models
from transport import Sampler, create_transport

from tianyi.models.imagenet_sampling import main


def load_model(*, device="cuda"):
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    path = hf_hub_download(
        "zelaki/SiT-ReDi-XL-2",
        "model.ckpt",
        revision="da108b5edb820ef0eed653770b381e0582004b82",
    )
    net = SiT_models["SiT-XL/2"](
        input_size=32, num_classes=1000, learn_sigma=True, in_channels=12
    )
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    net.load_state_dict(checkpoint.get("ema", checkpoint))
    vae = AutoencoderKL.from_pretrained(
        "stabilityai/sd-vae-ft-mse",
        revision="31f26fdeee1355a5c34592e401dd41e45d25a493",
        use_safetensors=True,
    ).to(device)
    transport = create_transport("Linear", "velocity", None, None, None)
    sample = Sampler(transport).sample_sde(
        sampling_method="Euler",
        diffusion_form="sigma",
        diffusion_norm=1.0,
        last_step="Mean",
        last_step_size=0.04,
        num_steps=30,
    )
    return net.to(device).eval(), vae.eval(), sample


@torch.no_grad()
def generate(net, vae, sample, *, label, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    noise = torch.randn(1, 12, 32, 32, device="cuda")
    labels = torch.tensor([label, 1000], device="cuda")
    latents = sample(
        torch.cat([noise, noise]), net.forward_with_cfg_vae, y=labels, cfg_scale=2.4
    )[-1]
    return vae.decode(latents[:1, :4] / 0.18215).sample


if __name__ == "__main__":
    main(load_model, generate, __doc__)
