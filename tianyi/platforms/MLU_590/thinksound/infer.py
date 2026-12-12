"""Generate nine seconds of stereo sound from a video and a caption."""

import argparse
import csv
import json
import math
import os
import random
import subprocess
import sys
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from ThinkSound.inference.sampling import sample_discrete_euler
from ThinkSound.models import create_model_from_config
from ThinkSound.models.utils import load_ckpt_state_dict

from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.thinksound.weights import checkpoints

DEVICE = "mlu:0"
SOURCE = Path("/opt/tianyi/thinksound")
SECONDS = 9
SAMPLE_RATE = 44100
LATENTS = round(SAMPLE_RATE / 64 / 32 * SECONDS)


def load_model(weights):
    config = json.loads(
        (SOURCE / "ThinkSound/configs/model_configs/thinksound.json").read_text()
    )
    config["sample_size"] = SECONDS * SAMPLE_RATE
    config["model"]["diffusion"]["config"].update(
        sync_seq_len=24 * SECONDS,
        clip_seq_len=8 * SECONDS,
        latent_seq_len=LATENTS,
    )
    model = create_model_from_config(config)
    model.load_state_dict(
        torch.load(weights / "thinksound_light.ckpt", map_location="cpu")
    )
    model.pretransform.load_state_dict(
        load_ckpt_state_dict(str(weights / "vae.ckpt"), prefix="autoencoder.")
    )
    return model.to(DEVICE).eval()


def synthesize(model, features, seed, output):
    os.environ["PL_GLOBAL_SEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.mlu.manual_seed_all(seed)
    with np.load(features) as data:
        meta = {
            key: torch.from_numpy(value).to(DEVICE)
            for key, value in data.items()
            if np.issubdtype(value.dtype, np.number)
        }
    meta.update(
        id=features.stem,
        path=str(features),
        relpath=features.name,
        video_exist=torch.tensor(True, device=DEVICE),
    )

    with torch.inference_mode(), torch.amp.autocast("mlu", dtype=torch.float16):
        condition = model.conditioner([meta], DEVICE)
        inputs = model.get_conditioning_inputs(condition)
        noise = torch.randn((1, model.io_channels, LATENTS), device=DEVICE)
        latent = sample_discrete_euler(
            model.model, noise, 24, cfg_scale=5.0, batch_cfg=True, **inputs
        )
        audio = model.pretransform.decode(latent)

    peak = audio.abs().max().item()
    if not math.isfinite(peak) or peak <= 0:
        raise ValueError(f"Invalid audio peak for {features.stem}: {peak}")
    pcm = audio[0].float().div(peak).clamp(-1, 1).mul(32767).to(torch.int16).cpu()
    with wave.open(str(output), "wb") as stream:
        stream.setnchannels(2)
        stream.setsampwidth(2)
        stream.setframerate(SAMPLE_RATE)
        stream.writeframes(pcm.T.contiguous().numpy().tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--video", type=Path)
    inputs.add_argument("--manifest", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    output = args.output if args.manifest else args.output.parent
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as folder:
        work = Path(folder)
        if args.manifest:
            manifest = args.manifest
            videos = manifest.parent / "videos"
        else:
            if not args.prompt:
                parser.error("--video requires --prompt")
            videos = work
            (videos / "clip.mp4").symlink_to(args.video.resolve(strict=True))
            manifest = work / "clip.csv"
            with manifest.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["id", "caption", "caption_cot", "seed"])
                writer.writerow(["clip", args.prompt, args.prompt, args.seed])

        with manifest.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            if not row["id"] or Path(row["id"]).name != row["id"]:
                raise ValueError(f"Invalid clip name: {row['id']}")

        weights = checkpoints()
        # Run extraction in a separate process to release the encoders before loading the audio model.
        subprocess.run(
            [
                sys.executable,
                "-m",
                "extract_latents",
                "--root",
                videos,
                "--tsv_path",
                manifest,
                "--save-dir",
                work,
                "--duration_sec",
                str(SECONDS),
                "--synchformer_ckpt",
                weights / "synchformer_state_dict.pth",
                "--use_half",
            ],
            check=True,
        )
        set_precision()
        model = load_model(weights)
        for row in rows:
            stem = row["id"]
            target = output / f"{stem}.wav" if args.manifest else args.output
            synthesize(model, work / f"{stem}.npz", int(row["seed"]), target)


if __name__ == "__main__":
    main()
