"""Sample latent DDPM previews on one Ascend 910B."""

import torch
from diffusers.models.attention_processor import AttnProcessor

from tianyi.models.latent_32_ga8.infer import decode, load_models, parse_args
from tianyi.platforms.Ascend_910B.ddpm import capture
from tianyi.platforms.Ascend_910B.ddpm_noise import scheduler_noise
from tianyi.platforms.Ascend_910B.device import use_fp32


@torch.inference_mode()
def main():
    args = parse_args()
    use_fp32()
    unet, scheduler, vae = load_models("npu:0")
    for model in (unet, vae):
        for module in model.modules():
            if hasattr(module, "set_processor"):
                module.set_processor(AttnProcessor())

    size = unet.config.sample_size
    shape = (1, unet.config.in_channels, size, size)
    timesteps = scheduler.timesteps.to(unet.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for position in range(args.count):
        seed = args.seed + position
        generator = torch.Generator(unet.device).manual_seed(seed)
        with scheduler_noise(seed, len(timesteps)) as draw:
            latent = draw(shape, device=unet.device, dtype=unet.dtype)
            latent *= scheduler.init_noise_sigma
            if position == 0:
                buffer, step, graph, prediction = capture(unet, latent, timesteps[:1])
            for index, t in enumerate(scheduler.timesteps):
                buffer.copy_(scheduler.scale_model_input(latent, t))
                step.copy_(timesteps[index : index + 1])
                graph.replay()
                latent = scheduler.step(
                    prediction, t, latent, generator=generator
                ).prev_sample
        preview = decode(vae, latent)
        preview.save(args.output_dir / f"{position:04d}.png")


if __name__ == "__main__":
    main()
