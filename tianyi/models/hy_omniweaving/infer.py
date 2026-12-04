"""Generate a video from one reference image using HY-OmniWeaving."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.hunyuan_video15 import prepare_assets
from tianyi.models.video_diffusion import read_requests

SOURCE = Path("/opt/tianyi/omniweaving/generate.py")


def generate(root, options, request):
    output = Path(request["output"]).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            SOURCE,
            "--model_path",
            root,
            "--ref_image_paths",
            Path(request["image"]).resolve(),
            "--prompt",
            request["prompt"],
            "--seed",
            str(request["seed"]),
            "--output_path",
            output,
            *options,
        ],
        cwd=SOURCE.parent,
        check=True,
    )


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    options = [
        argument
        for name, value in config["sampling"].items()
        for argument in (f"--{name}", str(value))
    ]
    with TemporaryDirectory(prefix="hy-omniweaving-") as directory:
        root = Path(directory)
        prepare_assets(config["checkpoints"], root)
        transformer = root / "transformer"
        settings = json.loads((transformer / "publisher_config.json").read_text())
        settings["attn_mode"] = "flash2"
        (transformer / "config.json").write_text(json.dumps(settings))
        for request in requests:
            generate(root, options, request)


if __name__ == "__main__":
    main()
