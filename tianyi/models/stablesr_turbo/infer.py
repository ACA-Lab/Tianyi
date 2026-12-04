"""Restore images with IceClear's four-step StableSR Turbo sampler."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download

from tianyi.models.image_to_image import read_requests

AUTHOR = Path("/opt/tianyi/stablesr-turbo")


def restore(request, model, decoder, sampling):
    source = Path(request["image"]).resolve()
    output = Path(request["output"]).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="stablesr-") as folder:
        work = Path(folder)
        inputs = work / "input"
        inputs.mkdir()
        (inputs / ("fixture" + source.suffix.lower())).symlink_to(source)
        result = work / "result"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.sr_val_ddpm_text_T_vqganfin_old",
                "--config",
                "configs/stableSRNew/v2-finetune_text_T_512.yaml",
                "--ckpt",
                model,
                "--vqgan_ckpt",
                decoder,
                "--init-img",
                inputs,
                "--outdir",
                result,
                "--seed",
                str(request["seed"]),
                *sampling,
            ],
            cwd=AUTHOR,
            check=True,
        )
        shutil.copyfile(result / "fixture.png", output)


def main():
    requests = read_requests(__doc__, prompt_required=False)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    model = hf_hub_download(**config["checkpoint"])
    decoder = hf_hub_download(**config["decoder"])
    for row in requests:
        restore(row, model, decoder, config["author_args"])


if __name__ == "__main__":
    main()
