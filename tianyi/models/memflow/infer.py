"""Generate a video with MemFlow's adaptive latent memory."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests

SOURCE = Path("/opt/tianyi/memflow")


def main():
    requests = read_requests(__doc__)
    spec = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoints = Path(snapshot_download(**spec["checkpoint"])).resolve()
    wan = Path(snapshot_download(**spec["wan"])).resolve()
    config = spec["sampling"]
    config["generator_ckpt"] = str(checkpoints / "base.pt")
    config["lora_ckpt"] = str(checkpoints / "lora.pt")
    config["request_prompts"] = [row["prompt"] for row in requests]
    config["request_seeds"] = [row["seed"] for row in requests]
    config["seed"] = requests[0]["seed"]

    with TemporaryDirectory(prefix="memflow-") as directory:
        work = Path(directory)
        (work / "wan_models").mkdir()
        (work / "wan_models" / config["model_name"]).symlink_to(wan)
        generated = work / "videos"
        config["output_folder"] = str(generated)
        config_file = work / "config.json"
        config_file.write_text(json.dumps(config))
        subprocess.run(
            [sys.executable, SOURCE / "inference.py", "--config_path", config_file],
            cwd=work,
            check=True,
        )

        for index, request in enumerate(requests):
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(generated / f"rank0-{index}-0_lora.mp4", output)


if __name__ == "__main__":
    main()
