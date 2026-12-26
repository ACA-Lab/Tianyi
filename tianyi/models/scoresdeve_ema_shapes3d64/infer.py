"""Generate 64×64 images from seeded noise with ScoreSDE VE Shapes3D."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
from huggingface_hub import snapshot_download


def load_source(path):
    spec = spec_from_file_location(path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_pipeline(device="cuda:0"):
    root = Path(
        snapshot_download(
            "eurecom-ds/scoresdeve-ema-shapes3d-64",
            revision="c6966d261b161d4c2472f73f2554ba9b1fd23cf4",
            allow_patterns=["pipeline.py", "unet/*", "scheduler/*"],
        )
    )
    unet_module = load_source(root / "unet/unet_model.py")
    scheduler_module = load_source(root / "scheduler/sde_ve_scheduler.py")
    pipeline_module = load_source(root / "pipeline.py")
    unet = unet_module.UNet2DModel.from_pretrained(
        root / "unet", torch_dtype=torch.float32, local_files_only=True
    ).to(device)
    scheduler = scheduler_module.ScoreSdeVeScheduler.from_pretrained(
        root / "scheduler", local_files_only=True
    )
    return pipeline_module.ScoreSdeVePipeline(unet=unet, scheduler=scheduler).to(device)


def main(device="cuda:0"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=59500)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")

    pipe = load_pipeline(device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for start in range(0, args.count, 4):
            indices = range(start, min(start + 4, args.count))
            generators = [
                torch.Generator(device="cpu").manual_seed(args.seed + i)
                for i in indices
            ]
            images = pipe(
                batch_size=len(generators),
                generator=generators,
                num_inference_steps=1000,
            ).images
            for index, image in zip(indices, images):
                image.convert("RGB").save(args.output_dir / f"{index:04d}.png")


if __name__ == "__main__":
    main()
