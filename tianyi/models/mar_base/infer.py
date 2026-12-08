"""Sample 256-pixel ImageNet classes with MAR-Base and its KL-16 autoencoder."""

from functools import partial
from pathlib import Path

import mar_source
import numpy as np
import torch
from mar_source.mar import mar_base
from mar_source.vae import AutoencoderKL
from safetensors.torch import load_file

from tianyi.models.imagenet_sampling import main as sample_classes


def load_model(*, device):
    torch.set_num_threads(4)
    root = Path(mar_source.__file__).parent
    model = mar_base(
        buffer_size=64, diffloss_d=6, diffloss_w=1024, num_sampling_steps="100"
    ).to(device)
    model.load_state_dict(load_file(root / "mar-base.safetensors"))
    vae = AutoencoderKL(
        embed_dim=16, ch_mult=(1, 1, 2, 2, 4), ckpt_path=str(root / "kl16.safetensors")
    )
    return model.eval(), vae.to(device).eval()


@torch.inference_mode()
def generate(model, vae, *, label, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    with torch.autocast(torch.device(device).type, dtype=torch.float16):
        tokens = model.sample_tokens(
            bsz=1,
            num_iter=64,
            cfg=4,
            cfg_schedule="constant",
            labels=torch.tensor([label], device=device),
            temperature=1.0,
            progress=False,
        )
        return vae.decode(tokens / 0.2325)


def main(device="cuda"):
    sample_classes(
        partial(load_model, device=device), partial(generate, device=device), __doc__
    )


if __name__ == "__main__":
    main()
