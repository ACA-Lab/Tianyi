"""Run SCAIL-Preview on five MLU590 cards with a reference image and pose video."""

import argparse
import fcntl
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download
from torch.hub import get_dir

SOURCE = Path("/opt/tianyi/scail-preview")
REVISION = "664b128c041f58c0c9355da72263801752a936ad"
WEIGHTS = (
    "model/1/mp_rank_00_model_states.pt",
    "Wan2.1_VAE.pth",
    "models_clip_open-clip-xlm-roberta-large-vit-huge-14-onlyvisual.pth",
    "umt5-xxl/*",
)


def get_checkpoint():
    snapshot = snapshot_download(
        "zai-org/SCAIL-Preview", revision=REVISION, allow_patterns=list(WEIGHTS)
    )
    cache = Path(get_dir()) / "scail-preview" / REVISION
    cache.mkdir(parents=True, exist_ok=True)
    checkpoint = cache / "SCAIL.safetensors"
    with (cache / ".convert.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not checkpoint.exists():
            with TemporaryDirectory(dir=cache) as work:
                staging = Path(work) / checkpoint.name
                subprocess.run(
                    [
                        sys.executable,
                        SOURCE / "convert.py",
                        "--scail-dir",
                        snapshot,
                        "--save-path",
                        staging,
                    ],
                    check=True,
                )
                staging.replace(checkpoint)
    return snapshot, checkpoint


def generate(requests, seed):
    snapshot, checkpoint = get_checkpoint()
    with TemporaryDirectory(prefix="scail-preview-", dir="/outputs") as work:
        work = Path(work)
        tasks = work / "tasks.txt"
        tasks.write_text(
            "".join(
                f"{' '.join(row['prompt'].split())}@@{Path(row['condition']).resolve()}\n"
                for row in requests
            ),
            encoding="utf-8",
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=5",
                SOURCE / "generate.py",
                "--model",
                "SCAIL-14B",
                "--ckpt_dir",
                snapshot,
                "--scail_path",
                checkpoint,
                "--scail_config_path",
                SOURCE / "configs/config-14b.json",
                "--txt",
                tasks,
                "--target_w",
                "896",
                "--target_h",
                "512",
                "--sample_solver",
                "unipc",
                "--sample_steps",
                "40",
                "--sample_shift",
                "3.0",
                "--sample_guide_scale",
                "5.0",
                "--base_seed",
                str(seed),
                "--t5_fsdp",
                "--dit_fsdp",
                "--offload_model",
                "true",
                "--save_dir",
                work,
                "--save_file",
                "generated.mp4",
            ],
            check=True,
        )
        for position, request in enumerate(requests):
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(work / f"{position:07d}/generated.mp4", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--requests", type=Path, help="Ordered JSONL batch")
    inputs.add_argument(
        "--condition", type=Path, help="Directory with ref.jpg and rendered.mp4"
    )
    parser.add_argument("--prompt", default="")
    parser.add_argument("--output", type=Path, default=Path("/outputs/scail.mp4"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.requests:
        requests = [
            json.loads(line)
            for line in args.requests.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        requests = [
            {"condition": args.condition, "prompt": args.prompt, "output": args.output}
        ]
    generate(requests, args.seed)


if __name__ == "__main__":
    main()
