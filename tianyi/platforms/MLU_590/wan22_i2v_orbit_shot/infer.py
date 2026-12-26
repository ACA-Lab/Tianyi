"""Run the Wan2.2 Orbit Shot high- and low-noise adapters on MLU590."""

import sys

import torch
import torch_mlu  # noqa: F401


def make_generator(device, seed):
    torch.manual_seed(seed)
    torch.mlu.manual_seed_all(seed)
    return torch.Generator(device).manual_seed(seed)


def main():
    # The archived model uses PyTorch SDPA.
    sys.modules["xformers"] = None
    sys.modules["transformer_engine"] = None
    from diffusers.utils import export_to_video

    from tianyi.models.wan22_i2v_orbit_shot.infer import main as orbit_shot

    orbit_shot(device="mlu:0", generator_for=make_generator, save_video=export_to_video)


if __name__ == "__main__":
    main()
