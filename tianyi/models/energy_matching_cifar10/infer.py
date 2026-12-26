"""Generate unconditional CIFAR-10 images with the Energy Matching Heun sampler."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torchsde
from huggingface_hub import hf_hub_download
from network_transformer_vit import EBViTModelWrapper
from PIL import Image


class BrownianBatch:
    """Keep the Brownian path for each seed independent of its shard and batch."""

    def __init__(self, seeds, values, t_end):
        self.shape = values.shape
        self.dtype = values.dtype
        self.device = values.device
        self.levy_area_approximation = "none"
        self.paths = [
            torchsde.BrownianInterval(
                t0=0.0,
                t1=t_end,
                size=(1, values.size(1)),
                dtype=self.dtype,
                device=self.device,
                entropy=seed,
                levy_area_approximation=self.levy_area_approximation,
            )
            for seed in seeds
        ]

    def __call__(self, start, end):
        return torch.cat([path(start, end) for path in self.paths])


class EnergySDE(torchsde.SDEStratonovich):
    def __init__(self, model, epsilon, noise_start):
        super().__init__(noise_type="diagonal")
        self.model = model
        self.epsilon = epsilon
        self.noise_start = noise_start

    def f(self, time, values):
        batch = len(values)
        images = values.reshape(batch, 3, 32, 32)
        return self.model(time.expand(batch).to(values.device), images).reshape_as(
            values
        )

    def g(self, time, values):
        if float(time) < self.noise_start:
            return torch.zeros_like(values)
        return (2 * self.epsilon) ** 0.5 * torch.ones_like(values)


def load_model(config, device="cuda"):
    checkpoint = hf_hub_download(**config["checkpoint"])
    model = (
        EBViTModelWrapper(
            dim=(3, 32, 32),
            num_channels=128,
            num_res_blocks=2,
            channel_mult=[1, 2, 2, 2],
            attention_resolutions="16",
            num_heads=4,
            num_head_channels=64,
            dropout=0.1,
            patch_size=4,
            embed_dim=384,
            transformer_nheads=4,
            transformer_nlayers=8,
            output_scale=1000.0,
            energy_clamp=None,
        )
        .to(device)
        .eval()
    )
    with open(checkpoint, "rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != config["checkpoint_sha256"]:
            raise ValueError(
                "Energy Matching checkpoint does not match the pinned release"
            )
        source.seek(0)
        state = torch.load(source, map_location="cpu", weights_only=False)
    model.load_state_dict(state["ema_model"])
    return model


@torch.no_grad()
def generate(sde, seeds, t_end, step_size, device="cuda"):
    initial = torch.cat(
        [
            torch.randn(
                (1, 3, 32, 32),
                generator=torch.Generator(device=device).manual_seed(seed),
                device=device,
            )
            for seed in seeds
        ]
    )
    values = initial.flatten(1)
    times = torch.arange(
        0.0, t_end + 1e-9, step_size, device=device, dtype=initial.dtype
    )
    brownian = BrownianBatch(seeds, values, t_end)
    solution = torchsde.sdeint(
        sde, values, times, method="heun", dt=step_size, bm=brownian
    )
    images = solution[-1].reshape_as(initial).clamp(-1, 1)
    return ((images + 1.0) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    sampling = config["sampling"]
    sde = EnergySDE(
        load_model(config, device), sampling["epsilon"], sampling["noise_start"]
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    end = args.start + args.count
    for start in range(args.start, end, sampling["batch_size"]):
        positions = range(start, min(start + sampling["batch_size"], end))
        seeds = [args.seed + position for position in positions]
        for position, image in zip(
            positions,
            generate(sde, seeds, sampling["t_end"], sampling["step_size"], device),
        ):
            Image.fromarray(image).save(args.output_dir / f"{position:08d}.png")


if __name__ == "__main__":
    main()
