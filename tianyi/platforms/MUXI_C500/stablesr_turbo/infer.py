"""Run StableSR Turbo with a separate diffusion seed for each input image."""

import json
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

from tianyi.models.stablesr_turbo import infer


def restore_portraits(inputs, outputs):
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.sr_val_ddpm_text_T_vqganfin_old",
            "--config",
            "configs/stableSRNew/v2-finetune_text_T_512.yaml",
            "--ckpt",
            hf_hub_download(**config["checkpoint"]),
            "--vqgan_ckpt",
            hf_hub_download(**config["decoder"]),
            "--init-img",
            inputs.resolve(),
            "--outdir",
            outputs.resolve(),
            "--seed",
            "42",
            *config["author_args"],
        ],
        cwd=infer.AUTHOR,
        check=True,
    )


if __name__ == "__main__":
    infer.main()
