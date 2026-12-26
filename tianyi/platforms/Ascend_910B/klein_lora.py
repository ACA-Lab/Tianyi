"""Edit an image with Klein LoRAs that use the PyTorch 2.6 CPU generator."""

from pathlib import Path

from tianyi.models.flux2_klein import lora
from tianyi.models.flux2_klein.model import edit, load_pipeline
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_noise, start_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.klein import load


def main(name, *, thumbnail=False):
    use_fp32()
    config_path = Path(__file__).resolve().parents[2] / "models" / name / "config.json"

    def load_lora(config):
        pipe = load(config, loader=load_pipeline)
        prepare = pipe.prepare_latents
        stride = pipe.vae_scale_factor * 2

        # Diffusers chooses the output size after resizing the reference.
        def prepare_latents(**kwargs):
            shape = (
                kwargs["batch_size"],
                kwargs["num_latents_channels"] * 4,
                kwargs["height"] // stride,
                kwargs["width"] // stride,
            )
            seed = kwargs["generator"].initial_seed()
            kwargs["latents"] = cpu_noise(worker, seed, shape, kwargs["dtype"])
            return prepare(**kwargs)

        pipe.prepare_latents = prepare_latents
        return pipe, config.get("prompt_prefix")

    def edit_image(model, request, sampling):
        pipe, prefix = model
        if prefix:
            lora.edit(model, request, sampling, thumbnail=thumbnail)
        else:
            edit(pipe, request, sampling, image_list=False, generator_device="cpu")

    with start_generator() as worker:
        run_cli(load_lora, edit_image, config_path, __doc__)
