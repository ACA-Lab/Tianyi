"""Generate a first-turn video with the AnimeGamer Qiqi checkpoints."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests

SOURCE = Path("/opt/tianyi/animegamer")


def download_checkpoints(config):
    from tianyi.models.modelscope_files import download_files

    return {
        "AnimeGamer": Path(snapshot_download(**config["checkpoint"])),
        "Mistral-7B-Instruct-v0.1": download_files(**config["mistral"]),
        "t5-v1_1-xxl": download_files(**config["t5"]),
        "open_clip_pytorch_model.bin": (
            download_files(**config["open_clip"]) / "open_clip_pytorch_model.bin"
        ),
        "vae": download_files(**config["vae"]) / "vae",
    }


def generate(checkpoints, request):
    output = Path(request["output"]).resolve()
    prompt = request["prompt"].strip()
    if not prompt or len(prompt.splitlines()) != 1:
        raise ValueError("Provide a single non-empty first-turn instruction.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        work = Path(directory)
        for module in ("MLLM", "VDM_Decoder"):
            (work / module).symlink_to(SOURCE / module, target_is_directory=True)
        (work / "checkpoints").mkdir()
        for name, path in checkpoints.items():
            (work / "checkpoints" / name).symlink_to(path)
        (work / "game_demo").mkdir()
        (work / "game_demo/demo.txt").write_text(prompt + "\n", encoding="utf-8")

        subprocess.run(
            [sys.executable, SOURCE / "inference_MLLM.py"], cwd=work, check=True
        )
        subprocess.run(
            [
                sys.executable,
                SOURCE / "inference_Decoder.py",
                "--seed",
                str(request["seed"]),
            ],
            cwd=work,
            check=True,
        )
        (work / "results/videos/n_1.mp4").replace(output)


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoints = download_checkpoints(config)
    for request in requests:
        generate(checkpoints, request)


if __name__ == "__main__":
    main()
