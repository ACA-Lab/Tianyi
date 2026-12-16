"""Run Cornflower v7 with its hypernetwork and six textual inversions on MLU590."""

from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    prepare_runtime()
    from diffusers import KDPM2AncestralDiscreteScheduler
    from transformers import CLIPTextModel

    from tianyi.models.cornflower_v7.infer import load_pipeline as load_cornflower

    class Scheduler(KDPM2AncestralDiscreteScheduler):
        def set_timesteps(
            self, num_inference_steps, device=None, num_train_timesteps=None
        ):
            # Keep the Karras time grid on CPU until all coefficients have been computed.
            super().set_timesteps(
                num_inference_steps,
                device="cpu",
                num_train_timesteps=num_train_timesteps,
            )
            if device is not None:
                for name in (
                    "timesteps",
                    "log_sigmas",
                    "sigmas_up",
                    "sigmas_down",
                    "sigmas_interpol",
                ):
                    setattr(self, name, getattr(self, name).to(device))

    resize = CLIPTextModel.resize_token_embeddings

    def resize_embeddings(model, *args, **kwargs):
        # The six embeddings overwrite every new row.
        kwargs["mean_resizing"] = False
        return resize(model, *args, **kwargs)

    with patch.object(CLIPTextModel, "resize_token_embeddings", resize_embeddings):
        pipe = load_cornflower(config, device="mlu:0", scheduler_class=Scheduler)
    use_centered_group_norm(pipe.unet)
    use_centered_group_norm(pipe.vae)
    return pipe


def generate(pipe, prompt, *, seed, **sampling):
    from tianyi.models.cornflower_v7.infer import generate as sample

    randn = torch.randn
    counters = Counter()

    def draw(*args, **kwargs):
        native = randn(*args, **kwargs)
        generator = kwargs.get("generator")
        if generator is None:
            return native
        # Initial and ancestral noise use independent Philox streams.
        index = counters[generator]
        counters[generator] += 1
        values = normal_noise(
            generator.initial_seed(), index, native.numel(), round_words=True
        )
        return torch.from_numpy(values).reshape(native.shape).half().to(native.device)

    with patch.object(torch, "randn", draw):
        return sample(pipe, prompt, seed=seed, **sampling)


if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/cornflower_v7/config.json"
    run_cli(
        load_pipeline,
        config,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
