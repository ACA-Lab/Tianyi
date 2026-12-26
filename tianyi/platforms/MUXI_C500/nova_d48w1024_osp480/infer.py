"""Generate NOVA D48W1024 videos on MetaX C500."""

import json
from pathlib import Path

import torch
from diffusers.schedulers import scheduling_ddpm
from diffusers.utils import import_utils

from tianyi.models.video_diffusion import read_requests, write_video
from tianyi.platforms.MUXI_C500.nova_d48w1024_osp480.noise import noise_batch


def install_noise(transformer):
    denoise = transformer.denoise
    randn_tensor = scheduling_ddpm.randn_tensor

    def denoise_round(z, x, guidance_scaler, generator, pred_ids):
        # NOVA just drew x. Each draw advances the device generator by four.
        batch = noise_batch(
            generator.initial_seed(),
            generator.get_offset() - 4,
            len(transformer.sample_scheduler.timesteps),
            x.shape,
        )
        noise = iter(torch.from_numpy(batch).to(x.device))
        x.copy_(next(noise))

        def draw(*args, **kwargs):
            # Preserve the generator state used by the next prediction mask.
            return randn_tensor(*args, **kwargs).copy_(next(noise))

        scheduling_ddpm.randn_tensor = draw
        try:
            return denoise(z, x, guidance_scaler, generator, pred_ids)
        finally:
            scheduling_ddpm.randn_tensor = randn_tensor

    transformer.denoise = denoise_round


def main():
    requests = read_requests(__doc__)
    # The MACA extension lacks the optional FlashAttention bindings Diffusers imports.
    import_utils._flash_attn_available = False
    from tianyi.models.nova_d48w1024_osp480 import infer

    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    pipe = infer.load_nova(config).to(config["placement"])
    install_noise(pipe.transformer)
    with torch.inference_mode():
        for row in requests:
            generator = torch.Generator(device=config["generator_device"])
            generator.manual_seed(row["seed"])
            video = pipe(row["prompt"], generator=generator, **config["sampling"])
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            # URSA returns a flat list of PIL frames for a single clip.
            write_video(video.frames, str(output), config["fps"])


if __name__ == "__main__":
    main()
