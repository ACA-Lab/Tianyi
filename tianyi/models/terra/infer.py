"""Generate a road-video continuation with Terra v2."""

import argparse
import json
import math
import random
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import AutoModel

REPO = "turing-motors/Terra"
REVISION = "c6cbb419fd2b1b49b4b3fca8373207b33a4f7374"
WIDTH, HEIGHT = 512, 288
TOKENS_PER_FRAME = 576
CONTEXT = 3
FRAMES_PER_ROUND = 25
MAX_FRAMES = 50
DEFAULT_COMMAND = "curving_to_left/curving_to_left_moderate"


def author_inputs():
    frames = [
        Path(
            hf_hub_download(
                REPO, f"assets/conditioning_frames/{i:03d}.png", revision=REVISION
            )
        )
        for i in range(1, CONTEXT + 1)
    ]
    trajectories = Path(
        hf_hub_download(REPO, "assets/template_trajectory.json", revision=REVISION)
    )
    return frames, trajectories


def load_models(device="cuda"):
    options = dict(revision=REVISION, code_revision=REVISION, trust_remote_code=True)
    tokenizer = AutoModel.from_pretrained(
        REPO, subfolder="lfq_tokenizer_B_256_ema", **options
    )
    model = AutoModel.from_pretrained(REPO, subfolder="world_model_v2", **options)
    return tokenizer.to(device).eval(), model.to(device).eval()


def load_frames(paths, device="cuda"):
    frames = []
    for path in paths:
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB").resize((WIDTH, HEIGHT)))
        frames.append((rgb / 127.5 - 1.0).astype(np.float32))
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).to(device)


def action_inputs(trajectories, command, start, count, device="cuda"):
    times = np.arange(0.0, 3.0, 0.05)[9::10][:6]
    coordinates = np.asarray(
        trajectories[command]["instruction_trajs"][start : start + count]
    )
    points = coordinates[:, 9::10, :][:, :6, [1, 0]]
    time_column = np.broadcast_to(times[None, :, None], (count, 6, 1))
    actions = np.concatenate((points, time_column), axis=2).reshape(1, -1, 3)
    return torch.from_numpy(actions).to(device=device, dtype=torch.float32)


def generate(images, trajectories, command, seed, count=7):
    if not CONTEXT < count <= MAX_FRAMES:
        raise ValueError(f"Expected {CONTEXT + 1} to {MAX_FRAMES} frames")
    device = images.device.type
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.get_device_module(device).manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    tokenizer, model = load_models(device)

    with torch.inference_mode(), torch.autocast(device, dtype=torch.float16):
        inputs = tokenizer.tokenize(images).detach().unsqueeze(0)
    chunks = []
    step = FRAMES_PER_ROUND - CONTEXT
    overlap = CONTEXT * TOKENS_PER_FRAME
    for start in range(0, count - CONTEXT, step):
        length = min(FRAMES_PER_ROUND, count - start)
        actions = action_inputs(trajectories, command, start, length, device)
        with torch.inference_mode(), torch.autocast(device, dtype=torch.float16):
            tokens = model.generate(
                input_ids=inputs,
                actions=actions,
                do_sample=True,
                max_length=TOKENS_PER_FRAME * length,
                temperature=1.0,
                top_p=1.0,
                use_cache=True,
                pad_token_id=None,
                eos_token_id=None,
            )
        chunks.append(tokens[0, overlap if start else 0 :])
        inputs = tokens[:, -overlap:]

    config = tokenizer.config.encoder_decoder_config
    factor = math.prod(config["ch_mult"])
    shape = (count, HEIGHT // factor, WIDTH // factor, config["z_channels"])
    with torch.inference_mode(), torch.autocast(device, dtype=torch.float16):
        frames = tokenizer.decode_tokens(torch.cat(chunks), shape)
    frames = (frames.cpu().clamp(-1, 1) + 1) / 2
    return (255 * frames.permute(0, 2, 3, 1).numpy()).astype(np.uint8)


def write_video(path, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(path, frames, fps=10)


def main(*, device="cuda", generate_fn=generate):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, nargs=CONTEXT)
    parser.add_argument("--trajectories", type=Path)
    parser.add_argument("--command", default=DEFAULT_COMMAND)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frames", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.images is None or args.trajectories is None:
        author_frames, author_trajectories = author_inputs()
        args.images = args.images or author_frames
        args.trajectories = args.trajectories or author_trajectories
    frames = generate_fn(
        load_frames(args.images, device),
        json.loads(args.trajectories.read_text()),
        args.command,
        args.seed,
        args.frames,
    )
    write_video(args.output, frames)


if __name__ == "__main__":
    main()
