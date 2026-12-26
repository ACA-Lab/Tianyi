"""Encode the 33 RGB pose maps with the PyTorch 2.6 CPU VAE."""

import argparse
import hashlib
import json
import sys
from pathlib import Path


def requests():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--requests", type=Path)
    source.add_argument("--poses", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=1121)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        return args.cache, [
            json.loads(line) for line in args.requests.read_text().splitlines()
        ]
    if not args.prompt or not args.output:
        parser.error("--poses requires --prompt and --output")
    return args.cache, [
        dict(poses=args.poses, prompt=args.prompt, seed=args.seed, output=args.output)
    ]


def main():
    cache, rows = requests()
    sys.path.insert(0, "/opt/ComfyUI")
    sys.argv = [sys.argv[0], "--cpu", "--cpu-vae"]
    import comfy.options

    comfy.options.enable_args_parsing()
    import comfy.sd
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    from tianyi.models.comfy_video import download_weight
    from tianyi.models.ltx097_pose_control.nodes.pose_frames import PoseFrames

    torch.set_num_threads(8)
    root = Path(__file__).resolve().parents[3] / "models/ltx097_pose_control"
    models = json.loads((root / "config.json").read_text())["models"]
    checkpoint = next(spec for spec in models if spec["folder"] == "checkpoints")
    with safe_open(
        download_weight(checkpoint), framework="pt", device="cpu"
    ) as weights:
        state = {
            key[4:]: weights.get_tensor(key)
            for key in weights.keys()
            if key.startswith("vae.")
        }
        metadata = weights.metadata()
    with torch.inference_mode():
        vae = comfy.sd.VAE(
            sd=state, metadata=metadata, device=torch.device("cpu"), dtype=torch.float32
        )
        for row in rows:
            (pixels,) = PoseFrames().load(Path(row["poses"]).resolve())
            digest = hashlib.sha256(pixels.numpy()).hexdigest()
            latent = vae.encode(pixels)
            save_file({"samples": latent.contiguous()}, cache / f"{digest}.safetensors")
    (cache / "requests.json").write_text(json.dumps(rows, default=str))


if __name__ == "__main__":
    main()
