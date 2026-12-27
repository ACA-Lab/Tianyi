"""Run the DDPM denoising loop with a captured Ascend U-Net graph."""

from contextlib import nullcontext
from functools import partial
from pathlib import Path

import torch
from diffusers import DDIMScheduler
from diffusers.models.attention_processor import AttnProcessor
from diffusers.utils.torch_utils import randn_tensor

from tianyi.models.unconditional_ddpm import run_cli
from tianyi.platforms.Ascend_910B.ddpm_noise import scheduler_noise
from tianyi.platforms.Ascend_910B.device import use_fp32


def capture(unet, image, timestep):
    buffer = image.clone()
    step = timestep.clone()
    for _ in range(3):
        reference = unet(buffer, step).sample
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        prediction = unet(buffer, step).sample
    graph.replay()
    torch.testing.assert_close(reference.cpu(), prediction.cpu(), rtol=1e-4, atol=1e-4)
    return buffer, step, graph, prediction


def save_image(image, args, position):
    image.save(args.output_dir / f"{position:04d}.png")


@torch.inference_mode()
def generate(pipe, config, args, *, batch_size, philox, save=save_image):
    unet = pipe.unet.eval()
    for module in unet.modules():
        if hasattr(module, "set_processor"):
            module.set_processor(AttnProcessor())
    size = unet.config.sample_size
    shape = (size, size) if isinstance(size, int) else tuple(size)
    device = "cpu" if config.get("generator_device") == "cpu" else unet.device
    scheduler = pipe.scheduler
    graphs = {}
    for start in range(0, args.count, batch_size):
        positions = range(start, min(start + batch_size, args.count))
        generators = [
            torch.Generator(device).manual_seed(args.seed + i) for i in positions
        ]
        count = len(positions)
        steps = config["num_inference_steps"]
        noise = (
            scheduler_noise(
                args.seed + start, 1 if isinstance(scheduler, DDIMScheduler) else steps
            )
            if philox
            else nullcontext(randn_tensor)
        )
        with noise as draw:
            image = draw(
                (count, unet.config.in_channels, *shape),
                generator=generators,
                device=unet.device,
                dtype=unet.dtype,
            )
            scheduler.set_timesteps(steps)
            timesteps = scheduler.timesteps.to(unet.device)
            if count not in graphs:
                graphs[count] = capture(unet, image, timesteps[:1])
            buffer, step, graph, prediction = graphs[count]
            for i, timestep in enumerate(scheduler.timesteps):
                buffer.copy_(image)
                step.copy_(timesteps[i : i + 1])
                graph.replay()
                image = scheduler.step(
                    prediction, timestep, image, generator=generators
                ).prev_sample
        if not torch.isfinite(image).all().item():
            raise ValueError(f"Non-finite DDPM output at batch offset {start}")
        pixels = (image / 2 + 0.5).clamp(0, 1).float().cpu().permute(0, 2, 3, 1)
        for position, result in zip(positions, pipe.numpy_to_pil(pixels.numpy())):
            save(result, args, position)


def main(name, batch_size, *, philox=False):
    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    run_cli(
        config,
        device="npu:0",
        generate=partial(generate, batch_size=batch_size, philox=philox),
    )
