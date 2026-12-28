"""Generate clips with VideoCrafter2's DDIM sampler."""

import argparse
import json
from pathlib import Path

import torch
from funcs import batch_ddim_sampling, load_model_checkpoint, save_videos
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from utils.utils import instantiate_from_config

AUTHOR_CONFIG = Path("/opt/tianyi/videocrafter2/configs/inference_t2v_512_v2.0.yaml")


def load_model(checkpoint, *, device="cuda"):
    config = OmegaConf.load(AUTHOR_CONFIG)
    model = instantiate_from_config(config.model).to(device)
    return load_model_checkpoint(model, hf_hub_download(**checkpoint)).eval()


@torch.no_grad()
def generate(model, prompt, seed, sampling, *, seed_fn=None):
    if seed_fn is None:
        from pytorch_lightning import seed_everything as seed_fn

    seed_fn(seed)
    conditioning = {
        "c_crossattn": [model.get_learned_conditioning([prompt])],
        "fps": torch.tensor([sampling["conditioning_fps"]], device=model.device),
    }
    noise_shape = [
        1,
        model.channels,
        sampling["frames"],
        sampling["height"] // 8,
        sampling["width"] // 8,
    ]
    return batch_ddim_sampling(
        model,
        conditioning,
        noise_shape,
        n_samples=1,
        ddim_steps=sampling["steps"],
        ddim_eta=sampling["eta"],
        cfg_scale=sampling["guidance_scale"],
    )


def main(*, load=load_model, seed_fn=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument(
        "--requests", type=Path, help="JSONL with prompt, seed and output"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("/outputs/videocrafter2.mp4")
    )
    args = parser.parse_args()

    if args.requests:
        with args.requests.open() as file:
            requests = [json.loads(line) for line in file]
    else:
        requests = [vars(args)]

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    model = load(config["checkpoint"])
    for request in requests:
        output = Path(request["output"])
        if output.suffix != ".mp4":
            parser.error("VideoCrafter2 writes MP4 output")
        output.parent.mkdir(parents=True, exist_ok=True)
        frames = generate(
            model,
            request["prompt"],
            request["seed"],
            config["sampling"],
            seed_fn=seed_fn,
        )
        save_videos(frames, str(output.parent), [output.stem], fps=config["fps"])


if __name__ == "__main__":
    main()
