"""Generate text-to-video clips with MuseV ReferenceNet."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests

SOURCE = Path("/opt/tianyi/musev")


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoints = Path(snapshot_download(**config["checkpoint"]))
    (SOURCE / "checkpoints").symlink_to(checkpoints, target_is_directory=True)
    base = SOURCE / "checkpoints" / config["base_folder"]
    model = config["reference_model"]
    sampling = config["sampling"]
    command = [
        sys.executable,
        SOURCE / "scripts/inference/text2video.py",
        "--sd_model_name",
        base.name,
        "--unet_model_name",
        model,
        "--referencenet_model_name",
        model,
        "--ip_adapter_model_name",
        model,
        "--target_datas",
        "frozen_fixture",
        "--vision_clip_extractor_class_name",
        "ImageClipVisionFeatureExtractor",
        "--vision_clip_model_path",
        checkpoints / "IP-Adapter/models/image_encoder",
        "--vae_model_path",
        base / "vae",
    ]
    for name, value in sampling.items():
        command.extend([f"--{name}", str(value)])
    for request in requests:
        with TemporaryDirectory(prefix="musev-") as folder:
            directory = Path(folder)
            task = directory / "task.yaml"
            task.write_text(
                json.dumps(
                    [
                        {
                            "name": "frozen_fixture",
                            "prompt": request["prompt"],
                            "height": sampling["height"],
                            "width": sampling["width"],
                        }
                    ],
                    ensure_ascii=False,
                )
            )
            subprocess.run(
                [
                    *command,
                    "-test_data_path",
                    task,
                    "--output_dir",
                    directory,
                    "--seed",
                    str(request["seed"]),
                ],
                cwd=SOURCE,
                check=True,
            )
            (video,) = directory.rglob("*.mp4")
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(video, output)


if __name__ == "__main__":
    main()
