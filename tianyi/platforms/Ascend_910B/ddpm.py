"""Sample unconditional DDPM models on Ascend."""

from contextlib import nullcontext
from functools import partial
from pathlib import Path

import torch
from diffusers import DDIMScheduler
from diffusers.models.attention_processor import AttnProcessor
from diffusers.utils.torch_utils import randn_tensor

from tianyi.models.unconditional_ddpm import run_cli
from tianyi.platforms.Ascend_910B.ddpm_noise import sample_noise, scheduler_noise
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


def set_attention(unet, processor):
    for module in unet.modules():
        if hasattr(module, "set_processor"):
            module.set_processor(processor)


def save_image(image, args, position):
    image.save(args.output_dir / f"{position:04d}.png")


@torch.inference_mode()
def sample(pipe, config, args, *, save=save_image, processor=None):
    unet = pipe.unet.eval()
    if processor is not None:
        torch.set_float32_matmul_precision("highest")
        set_attention(unet, processor)
    scheduler = pipe.scheduler
    size = unet.config.sample_size
    shape = (size, size) if isinstance(size, int) else tuple(size)
    batch_size = config.get("batch_size", 1)
    use_cpu = config.get("generator_device") == "cpu"
    device = "cpu" if use_cpu else unet.device
    for start in range(0, args.count, batch_size):
        positions = range(start, min(start + batch_size, args.count))
        generators = [
            torch.Generator(device).manual_seed(args.seed + i) for i in positions
        ]
        generator = generators[0] if batch_size == 1 else generators
        noise = nullcontext(randn_tensor) if use_cpu else sample_noise()
        with noise as draw:
            image = draw(
                (len(positions), unet.config.in_channels, *shape),
                generator=generator,
                device=unet.device,
                dtype=unet.dtype,
            )
            scheduler.set_timesteps(config["num_inference_steps"])
            timesteps = scheduler.timesteps.to(unet.device)
            for i, timestep in enumerate(scheduler.timesteps):
                prediction = unet(image, timesteps[i : i + 1]).sample
                image = scheduler.step(
                    prediction, timestep, image, generator=generator
                ).prev_sample
        pixels = (image / 2 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1)
        for position, result in zip(positions, pipe.numpy_to_pil(pixels.numpy())):
            save(result.convert(config.get("output_mode", "RGB")), args, position)


@torch.inference_mode()
def generate(pipe, config, args, *, batch_size, philox, save=save_image):
    unet = pipe.unet.eval()
    set_attention(unet, AttnProcessor())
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
        if philox and batch_size == 1:
            noise = sample_noise()
        elif philox:
            draws = 1 if isinstance(scheduler, DDIMScheduler) else steps
            noise = scheduler_noise(args.seed + start, draws)
        else:
            noise = nullcontext(randn_tensor)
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


def main(name, batch_size=None, *, philox=False, processor=None):
    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    sampler = partial(sample, processor=processor)
    if batch_size is not None:
        sampler = partial(generate, batch_size=batch_size, philox=philox)
    run_cli(config, device="npu:0", generate=sampler)
