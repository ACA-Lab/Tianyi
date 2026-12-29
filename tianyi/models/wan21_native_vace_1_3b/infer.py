"""Run the Wan2.1 VACE reference-image CLI for one request or a JSONL batch."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests


def main(source="/opt/tianyi/wan21/generate.py"):
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    command = [
        sys.executable,
        source,
        *config["arguments"],
        "--ckpt_dir",
        checkpoint,
    ]
    with TemporaryDirectory(prefix="wan-reference-") as temporary:
        for row in requests:
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            reference = Path(row["image"]).resolve()
            if "," in str(reference):
                # The author CLI treats a comma as a separator between images.
                alias = Path(temporary) / ("reference" + reference.suffix)
                alias.unlink(missing_ok=True)
                alias.symlink_to(reference)
                reference = alias
            subprocess.run(
                [
                    *command,
                    "--prompt",
                    row["prompt"],
                    "--base_seed",
                    str(row["seed"]),
                    "--src_ref_images",
                    reference,
                    "--save_file",
                    output,
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
