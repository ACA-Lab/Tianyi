"""Run Hunyuan-GameCraft on one MetaX C500 with CPU offloading."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def run_gamecraft(module, *args):
    subprocess.run(
        [
            "scripts/run_muxic500.sh",
            "--bash",
            "-c",
            "export DISABLE_SP=1 CPU_OFFLOAD=1 NUM_GPU=1 PET_LOCAL_ADDR=127.0.0.1 "
            '&& exec python3 -B -m "$@"',
            "gamecraft",
            module,
            *args,
        ],
        cwd=ROOT,
        env={
            **os.environ,
            "TIANYI_MUXI_OMP_NUM_THREADS": "3",
            "PYTORCH_ENABLE_SAME_RAND_A100": "1",
            "TIANYI_MUXI_SHM_SIZE": "16g",
            "TIANYI_MUXI_PYTHONPATH": (
                "/workspace:/opt/tianyi/gamecraft:/opt/tianyi/gamecraft/deps:"
                "/opt/tianyi/imgedit-judge"
            ),
        },
        check=True,
    )


if __name__ == "__main__":
    run_gamecraft("tianyi.models.hunyuan_gamecraft.infer", *sys.argv[1:])
