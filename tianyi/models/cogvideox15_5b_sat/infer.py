"""Generate native image-conditioned video with CogVideoX 1.5 5B SAT."""

import json
import subprocess
import sys
from pathlib import Path
from shutil import copyfile, move
from tempfile import TemporaryDirectory

import yaml
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests

SAT = Path("/opt/tianyi/cogvideo-sat/sat")


def generate(checkpoint, sampling, request):
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        work = Path(directory)
        image = work / "input.png"
        copyfile(request["image"], image)
        prompt = work / "prompt.txt"
        prompt.write_text(f"{request['prompt']}@@{image}\n", encoding="utf-8")
        config = yaml.safe_load((SAT / "configs/cogvideox1.5_5b_i2v.yaml").read_text())
        model = config["model"]
        text_encoder = model["conditioner_config"]["params"]["emb_models"][0]["params"]
        text_encoder["model_dir"] = str(checkpoint / "t5-v1_1-xxl")
        model["first_stage_config"]["params"]["ckpt_path"] = str(
            checkpoint / "vae/3d-vae.pt"
        )
        config["args"] = {
            **sampling,
            "load": str(checkpoint / "transformer_i2v"),
            "input_file": str(prompt),
            "output_dir": str(work / "generated"),
        }
        override = work / "inference.yaml"
        override.write_text(yaml.safe_dump(config))
        subprocess.run(
            [
                sys.executable,
                SAT / "sample_video.py",
                "--base",
                override,
                "--seed",
                str(request["seed"]),
            ],
            cwd=SAT,
            check=True,
        )
        (video,) = (work / "generated").rglob("*.mp4")
        move(video, output)


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    for request in requests:
        generate(checkpoint, config["sampling"], request)


if __name__ == "__main__":
    main()
