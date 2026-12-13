"""Predict a driving video from its first RGB frame with Vista."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from pytorch_lightning import seed_everything
from sample import load_img
from sample_utils import (
    do_sample,
    init_embedder_options,
    init_sampling,
    load_model_from_config,
    perform_save_locally,
    set_lowvram_mode,
)

HERE = Path(__file__).parent
AUTHOR_CONFIG = Path("/opt/tianyi/vista/src/configs/inference/vista.yaml")
CONDITION_KEYS = [
    "cond_frames",
    "cond_frames_without_noise",
    "command",
    "trajectory",
    "speed",
    "angle",
    "goal",
]


def load_model(config):
    checkpoint = hf_hub_download(**config["checkpoint"])
    image_encoder = hf_hub_download(**config["image_encoder"])
    architecture = OmegaConf.load(AUTHOR_CONFIG)
    embedders = architecture.model.params.conditioner_config.params.emb_models
    image_embedder = next(
        item for item in embedders if item.input_key == "cond_frames_without_noise"
    )
    image_embedder.params.open_clip_embedding_config.params.version = image_encoder
    set_lowvram_mode(True)
    return load_model_from_config(architecture, checkpoint)


def generate(model, image, seed, height, width, n_frames, n_steps, cfg_scale, cond_aug):
    seed_everything(seed)
    frame = load_img(image, height, width)
    images = torch.stack([frame] * n_frames)
    cond = frame[None]
    keys = {embedder.input_key for embedder in model.conditioner.embedders}
    values = init_embedder_options(keys)
    values.update(
        cond_frames_without_noise=cond,
        cond_aug=cond_aug,
        cond_frames=cond + cond_aug * torch.randn_like(cond),
    )
    sampler = init_sampling(
        guider="VanillaCFG", steps=n_steps, cfg_scale=cfg_scale, num_frames=n_frames
    )
    outputs, _, _ = do_sample(
        images,
        model,
        sampler,
        values,
        num_rounds=1,
        num_frames=n_frames,
        force_uc_zero_embeddings=CONDITION_KEYS,
        initial_cond_indices=[0],
    )
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument(
        "--requests", type=Path, help="JSON array of image paths and seeds"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    args = parser.parse_args()
    requests = (
        json.loads(args.requests.read_text())
        if args.requests
        else [{"image": str(args.image), "seed": args.seed}]
    )
    config = json.loads(args.config.read_text())
    model = load_model(config)
    for position, request in enumerate(requests):
        output = generate(
            model, request["image"], request["seed"], **config["sampling"]
        )
        perform_save_locally(str(args.output_dir), output, "videos", "IMG", position)
        perform_save_locally(str(args.output_dir), output, "images", "IMG", position)


if __name__ == "__main__":
    main()
