import argparse
import csv
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torchaudio
from huggingface_hub import snapshot_download
from ThinkSound.inference.sampling import sample_discrete_euler
from ThinkSound.models import create_model_from_config
from ThinkSound.models.utils import load_ckpt_state_dict

REPO_ID = "FunAudioLLM/ThinkSound"
REVISION = "7f152d1a088f91b21307337060216f0dec8d4a8f"
UPSTREAM = Path("/opt/tianyi/thinksound")
DEVICE = "cuda:0"
DURATION = 9.0


def extract_features(requests, checkpoint, directory):
    videos = directory / "videos"
    videos.mkdir()
    manifest = directory / "inputs.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("id", "caption", "caption_cot"))
        for index, request in enumerate(requests):
            name = f"video_{index:04d}"
            (videos / f"{name}.mp4").symlink_to(
                Path(request["video"]).resolve(strict=True)
            )
            writer.writerow(
                (
                    name,
                    request["caption"],
                    request.get("caption_cot", request["caption"]),
                )
            )

    features = directory / "features"
    subprocess.run(
        [
            sys.executable,
            str(UPSTREAM / "extract_latents.py"),
            "--root",
            str(videos),
            "--tsv_path",
            str(manifest),
            "--save-dir",
            str(features),
            "--duration_sec",
            str(DURATION),
            "--synchformer_ckpt",
            str(checkpoint),
            "--use_half",
        ],
        check=True,
    )
    return features


def load_model(checkpoints, device=DEVICE):
    config_path = UPSTREAM / "ThinkSound/configs/model_configs/thinksound.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    sample_rate = config["sample_rate"]
    config["sample_size"] = DURATION * sample_rate
    diffusion = config["model"]["diffusion"]["config"]
    diffusion["sync_seq_len"] = 24 * int(DURATION)
    diffusion["clip_seq_len"] = 8 * int(DURATION)
    diffusion["latent_seq_len"] = round(sample_rate / 64 / 32 * DURATION)
    model = create_model_from_config(config)
    model.load_state_dict(
        torch.load(
            checkpoints / "thinksound_light.ckpt", map_location="cpu", weights_only=True
        )
    )
    model.pretransform.load_state_dict(
        load_ckpt_state_dict(str(checkpoints / "vae.ckpt"), prefix="autoencoder.")
    )
    return model.to(device).eval(), sample_rate, diffusion["latent_seq_len"]


def generate(
    model, feature_path, seed, latent_length, steps, cfg_scale, *, randn=torch.randn
):
    device = next(model.parameters()).device
    with np.load(feature_path) as features:
        metadata = {
            name: torch.from_numpy(features[name]).to(device)
            for name in features.files
            if np.issubdtype(features[name].dtype, np.number)
        }
    metadata["video_exist"] = torch.tensor(True, device=device)

    os.environ["PL_GLOBAL_SEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.float16):
        conditioning = model.get_conditioning_inputs(
            model.conditioner([metadata], device)
        )
        noise = randn((1, model.io_channels, latent_length), device=device)
        latents = sample_discrete_euler(
            model.model,
            noise,
            steps,
            **conditioning,
            cfg_scale=cfg_scale,
            batch_cfg=True,
        )
        audio = model.pretransform.decode(latents)

    peak = audio.abs().amax().item()
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError(f"Invalid audio peak {peak} for {feature_path.name}")
    return audio.float().div(peak).clamp(-1, 1).mul(32767).to(torch.int16)[0].cpu()


def main(*, device=DEVICE, randn=torch.randn, save=torchaudio.save):
    parser = argparse.ArgumentParser(
        description="Generate stereo audio for video with ThinkSound."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument(
        "--requests",
        type=Path,
        help="JSONL containing video, caption, seed and output for each request.",
    )
    parser.add_argument("--caption")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--cfg-scale", type=float, default=5.0)
    args = parser.parse_args()
    if args.video is not None:
        if args.caption is None or args.output is None:
            parser.error("--video requires --caption and --output")
        requests = [
            {
                "video": args.video,
                "caption": args.caption,
                "seed": args.seed,
                "output": args.output,
            }
        ]
    else:
        requests = [
            json.loads(line)
            for line in args.requests.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    checkpoints = Path(
        snapshot_download(
            REPO_ID,
            revision=REVISION,
            allow_patterns=[
                "thinksound_light.ckpt",
                "synchformer_state_dict.pth",
                "vae.ckpt",
            ],
        )
    )
    with TemporaryDirectory(prefix="thinksound-") as temporary:
        features = extract_features(
            requests, checkpoints / "synchformer_state_dict.pth", Path(temporary)
        )
        model, sample_rate, latent_length = load_model(checkpoints, device)
        for index, request in enumerate(requests):
            audio = generate(
                model,
                features / f"video_{index:04d}.npz",
                request["seed"],
                latent_length,
                args.steps,
                args.cfg_scale,
                randn=randn,
            )
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            save(str(output), audio, sample_rate)


if __name__ == "__main__":
    main()
