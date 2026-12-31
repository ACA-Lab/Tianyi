"""Capture one FP32 Score SDE VE predictor-corrector step on Ascend."""

import json
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import torch
from diffusers import ScoreSdeVePipeline, ScoreSdeVeScheduler
from diffusers.models import resnet
from diffusers.models.downsampling import FirDownsample2D
from diffusers.models.upsampling import FirUpsample2D, upfirdn2d_native

from tianyi.models.score_sde import load_pipeline
from tianyi.models.unconditional_ddpm import parse_args, run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32


@contextmanager
def static_filters(model):
    # Creating FIR coefficients on the host inside the graph breaks replay.
    taps = (1, 3, 3, 1)
    base = torch.tensor(taps, dtype=torch.float32)
    kernel = torch.outer(base, base)
    kernel /= kernel.sum()
    up = (kernel * 4).to(model.device)
    down = kernel.to(model.device)

    def upsample(x, kernel=taps):
        if tuple(kernel) != taps:
            raise ValueError("Unexpected upsampling kernel")
        return upfirdn2d_native(x, up, up=2, pad=(2, 1))

    def downsample(x, kernel=taps):
        if tuple(kernel) != taps:
            raise ValueError("Unexpected downsampling kernel")
        return upfirdn2d_native(x, down, down=2, pad=(1, 1))

    original = resnet.upsample_2d, resnet.downsample_2d
    layers = {}
    try:
        for layer in model.modules():
            if isinstance(layer, (FirUpsample2D, FirDownsample2D)):
                if layer.use_conv or tuple(layer.fir_kernel) != taps:
                    raise ValueError("Expected a fixed separable FIR filter")
                layers[layer] = layer.forward
                layer.forward = (
                    upsample if isinstance(layer, FirUpsample2D) else downsample
                )
        resnet.upsample_2d, resnet.downsample_2d = upsample, downsample
        yield
    finally:
        resnet.upsample_2d, resnet.downsample_2d = original
        for layer, forward in layers.items():
            layer.forward = forward


def denoise(model, snr, image, sigma, high, low, correction, prediction):
    score = model(image, sigma).sample
    # The corrector uses a single step size for all images in the batch.
    norm = torch.norm(score.flatten(1), dim=-1).mean()
    noise_norm = torch.norm(correction.flatten(1), dim=-1).mean()
    alpha = ((snr * noise_norm / norm) ** 2 * 2).reshape(-1, 1, 1, 1)
    corrected = image + alpha * score + ((alpha * 2) ** 0.5) * correction
    score = model(corrected, sigma).sample
    diffusion = (high**2 - low**2) ** 0.5
    drift = torch.zeros_like(corrected) - diffusion**2 * score
    mean = corrected - drift
    return mean + diffusion * prediction, mean


class DenoisingGraph:
    def __init__(self, step, inputs):
        self.inputs = [tensor.clone() for tensor in inputs]
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            for _ in range(3):
                eager = step(*self.inputs)
        torch.npu.current_stream().wait_stream(stream)
        torch.npu.synchronize()
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph, stream=stream):
            self.outputs = step(*self.inputs)
        self.graph.replay()
        torch.npu.synchronize()
        for reference, actual in zip(eager, self.outputs):
            torch.testing.assert_close(reference, actual, rtol=1e-5, atol=1e-5)

    def __call__(self, *inputs):
        for buffer, tensor in zip(self.inputs, inputs):
            buffer.copy_(tensor)
        self.graph.replay()
        return self.outputs


def noise(generators, size):
    return torch.cat(
        [
            torch.randn((1, 3, size, size), generator=g, dtype=torch.float32)
            for g in generators
        ]
    )


@torch.inference_mode()
def generate(pipe, config, args, *, validate_image=None):
    model = pipe.unet.eval()
    scheduler = pipe.scheduler
    if scheduler.config.correct_steps != 1:
        raise ValueError("The captured step requires exactly one correction")
    steps = config["num_inference_steps"]
    scheduler.set_timesteps(steps)
    scheduler.set_sigmas(steps)
    indices = (scheduler.timesteps * (steps - 1)).long()
    high = scheduler.discrete_sigmas[indices]
    low = scheduler.get_adjacent_sigma(indices, scheduler.timesteps)
    scales = torch.stack((scheduler.sigmas, high, low), dim=1).to(model.device)
    step = partial(denoise, model, scheduler.config.snr)
    graphs = {}
    batch = config["batch_size"]
    size = model.config.sample_size
    with static_filters(model):
        for start in range(0, args.count, batch):
            positions = range(start, min(start + batch, args.count))
            count = len(positions)
            generators = [
                torch.Generator().manual_seed(args.seed + i) for i in positions
            ]
            initial = noise(generators, size)
            if config["component_layout"] == "subfolders":
                image = initial.to(model.device) * scheduler.init_noise_sigma
            else:
                image = (initial * scheduler.init_noise_sigma).to(model.device)
            for index in range(steps):
                sigma, upper, lower = scales[index].unbind()
                inputs = (
                    image,
                    sigma.expand(count).contiguous(),
                    upper.view(1, 1, 1, 1),
                    lower.view(1, 1, 1, 1),
                    noise(generators, size).to(model.device, non_blocking=True),
                    noise(generators, size).to(model.device, non_blocking=True),
                )
                if count not in graphs:
                    graphs[count] = DenoisingGraph(step, inputs)
                image, mean = graphs[count](*inputs)
            if not torch.isfinite(mean).all().item():
                raise ValueError(
                    f"Non-finite batch starting at seed {args.seed + start}"
                )
            pixels = mean.clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()
            for i, result in zip(positions, pipe.numpy_to_pil(pixels)):
                if validate_image is not None:
                    validate_image(result)
                result.save(args.output_dir / f"{i:04d}.png")


def main(name, *, validate_image=None):
    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    run_cli(
        config,
        device="npu:0",
        generate=partial(generate, validate_image=validate_image),
        pipeline_class=ScoreSdeVePipeline,
        scheduler_class=ScoreSdeVeScheduler,
    )


def validate_celeba_image(image):
    if image.size != (64, 64):
        raise ValueError("Expected a 64×64 CelebA sample")


def run_custom(name, *, validate_image=None):
    args = parse_args()
    use_fp32()
    path = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    config = json.loads(path.read_text())
    pipe = load_pipeline(config["repo_id"], config["revision"], "npu:0")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    generate(pipe, config, args, validate_image=validate_image)
