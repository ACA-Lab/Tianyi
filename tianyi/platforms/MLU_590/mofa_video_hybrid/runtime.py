"""Configure the MOFA dependencies and latent generator."""

import sys


def setup():
    # MOFA uses the original ControlNet weights. PEFT needs a newer Accelerate.
    sys.modules["peft"] = None
    sys.modules["transformer_engine"] = None
    sys.modules["xformers"] = None

    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()


def align_latents():
    import torch
    from pipeline import pipeline

    from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise

    native = pipeline.randn_tensor

    def draw(*args, **kwargs):
        noise = native(*args, **kwargs)
        if noise.device.type == "cpu":
            return noise
        # Keep the CPU conditioning draw. Only the initial video latent uses
        # the 108-SM Philox layout, with subsequent Euler draws left on MLU.
        values = normal_noise(torch.initial_seed(), 0, noise.numel(), round_words=True)
        return torch.from_numpy(values.astype("float16")).view_as(noise).to(noise)

    pipeline.randn_tensor = draw
