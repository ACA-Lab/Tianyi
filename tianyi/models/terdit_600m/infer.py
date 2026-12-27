"""Sample ImageNet classes with TerDiT's 600M ternary EMA checkpoint."""

import json
from pathlib import Path

import torch
import torch.distributed as dist
from diffusers import AutoencoderKL
from diffusion import create_diffusion
from fairscale.nn.model_parallel.initialize import initialize_model_parallel
from huggingface_hub import snapshot_download
from models import DiT_models

from tianyi.models.imagenet_sampling import main


def load_model(device="cuda"):
    root = (
        Path(
            snapshot_download(
                "lucky-lance/TerDiT",
                revision="95795f0e2af93e93b8759b78dabd815d4a55efe3",
                allow_patterns=[
                    "600M_1750000/model_args.pth",
                    "600M_1750000/consolidated_ema_ternary.00-of-01.pth",
                ],
            )
        )
        / "600M_1750000"
    )
    args = torch.load(root / "model_args.pth", weights_only=False)
    side = args.image_size // 8
    dit = (
        DiT_models[args.model](
            input_size=side, num_classes=args.num_classes, qk_norm=args.qk_norm
        )
        .float()
        .to(device)
    )
    weights = torch.load(
        root / "consolidated_ema_ternary.00-of-01.pth",
        map_location="cpu",
        weights_only=False,
    )
    dit.load_state_dict(weights)
    vae = AutoencoderKL.from_pretrained(
        "stabilityai/sd-vae-ft-ema",
        revision="f04b2c4b98319346dad8c65879f680b1997b204a",
        use_safetensors=True,
    ).to(device)
    class_ids = json.loads(Path("/opt/tianyi/terdit/class_to_idx.json").read_text())
    return dit.eval(), vae.eval(), create_diffusion("50"), class_ids, side


@torch.no_grad()
def generate(dit, vae, diffusion, class_ids, side, *, label, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    noise = torch.randn(1, 4, side, side, device="cuda", dtype=torch.float32)
    return sample(dit, vae, diffusion, class_ids, noise, label=label)


def sample(dit, vae, diffusion, class_ids, noise, *, label):
    inputs = torch.cat([noise, noise])
    classes = torch.tensor([class_ids[str(label)], 1000], device=noise.device)
    result = diffusion.p_sample_loop(
        dit.forward_with_cfg,
        inputs.shape,
        inputs,
        clip_denoised=False,
        model_kwargs={"y": classes, "cfg_scale": 4.0},
        progress=False,
        device=noise.device,
    )
    return vae.decode(result[:1].float() / 0.18215).sample


if __name__ == "__main__":
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dist.init_process_group("nccl")
    try:
        initialize_model_parallel(1)
        main(load_model, generate, __doc__)
    finally:
        dist.destroy_process_group()
