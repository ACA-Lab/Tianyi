"""Generate a first-turn GameCraft video from one image and one action."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

SOURCE = Path("/opt/tianyi/gamecraft")
MODEL = "tencent/Hunyuan-GameCraft-1.0"
REVISION = "022caa8698ea7134cd7823875757e7322fe894d6"
ACTIONS = {
    "W": ("w", 0.2),
    "S": ("s", 0.2),
    "A": ("a", 0.2),
    "D": ("d", 0.2),
    "left": ("left_rot", 30.0),
    "right": ("right_rot", 30.0),
    "up": ("up_rot", 30.0),
    "down": ("down_rot", 30.0),
}
NEGATIVE_PROMPT = "overexposed, low quality, deformation, distortion, blurring, text, subtitles, static, black border."


DISTRIBUTED = ("-m", "torch.distributed.run", "--standalone", "--nproc-per-node=1")


def generate(requests, seed, *, launcher=DISTRIBUTED):
    from huggingface_hub import snapshot_download

    checkpoint = Path(
        snapshot_download(
            MODEL,
            revision=REVISION,
            allow_patterns=[
                "gamecraft_models/mp_rank_00_model_states.pt",
                "stdmodels/*",
            ],
            ignore_patterns=["*.h5", "*.msgpack", "*.ckpt", "*.bin"],
        )
    )
    rows = []
    for request in requests:
        action, speed = ACTIONS[request["action"]]
        output = Path(request["output"]).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        rows.append(
            {
                **request,
                "action": action,
                "speed": speed,
                "image": str(Path(request["image"]).resolve()),
                "output": str(output),
            }
        )
    with TemporaryDirectory() as directory:
        request_file = Path(directory) / "requests.json"
        request_file.write_text(json.dumps(rows))
        subprocess.run(
            [
                sys.executable,
                *launcher,
                SOURCE / "hymm_sp/sample_batch.py",
                "--image-path",
                rows[0]["image"],
                "--prompt",
                rows[0]["prompt"],
                "--add-neg-prompt",
                NEGATIVE_PROMPT,
                "--ckpt",
                checkpoint / "gamecraft_models",
                "--video-size",
                "704",
                "1216",
                "--image-start",
                "--action-list",
                rows[0]["action"],
                "--action-speed-list",
                str(rows[0]["speed"]),
                "--seed",
                str(seed),
                "--infer-steps",
                "6",
                "--cfg-scale",
                "2.0",
                "--flow-shift-eval-video",
                "5.0",
                "--cpu-offload",
                "--save-path",
                str(Path(rows[0]["output"]).parent),
            ],
            cwd=SOURCE,
            env={
                **os.environ,
                "MODEL_BASE": str(checkpoint / "stdmodels"),
                "TIANYI_GAMECRAFT_REQUESTS": str(request_file),
            },
            check=True,
        )


def main(*, launcher=DISTRIBUTED):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--image")
    parser.add_argument("--prompt")
    parser.add_argument("--action", choices=ACTIONS)
    parser.add_argument("--output")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.requests:
        requests = json.loads(args.requests.read_text())
    elif all((args.image, args.prompt, args.action, args.output)):
        requests = [
            {
                field: getattr(args, field)
                for field in ("image", "prompt", "action", "output", "seed")
            }
        ]
    else:
        parser.error(
            "Provide --requests or a complete --image, --prompt, --action and --output request."
        )
    generate(requests, args.seed, launcher=launcher)


if __name__ == "__main__":
    main()
