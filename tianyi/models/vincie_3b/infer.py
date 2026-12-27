"""Run one native VINCIE editing session per image on a single A100."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

from tianyi.models.image_to_image import run_cli

SOURCE = Path("/opt/tianyi/vincie")
ENCODER_CODE = Path("/opt/tianyi/vincie-qwen")


def load_pipeline(config, *, encoder_files=()):
    return Path(
        snapshot_download(
            **config["model"],
            allow_patterns=[
                "dit.pth",
                "vae.pth",
                "llm14b/*.bin",
                "llm14b/*.json",
                "llm14b/qwen.tiktoken",
                *encoder_files,
            ],
        )
    )


def edit(weights, request, sampling):
    source = Path(request["image"]).resolve()
    output = Path(request["output"])
    seed = request["seed"]
    with TemporaryDirectory(prefix="vincie-") as tmp:
        work = Path(tmp)
        # VINCIE's YAML resolves these paths against the process's working directory.
        (work / "models").symlink_to(SOURCE / "models", target_is_directory=True)
        checkpoint = work / "ckpt" / "VINCIE-3B"
        encoder = checkpoint / "llm14b"
        encoder.mkdir(parents=True)
        for name in ("dit.pth", "vae.pth"):
            (checkpoint / name).symlink_to(weights / name)
        for entry in (weights / "llm14b").iterdir():
            if entry.suffix in (".bin", ".json", ".tiktoken"):
                (encoder / entry.name).symlink_to(entry)
        for module in ENCODER_CODE.glob("*.py"):
            (encoder / module.name).symlink_to(module)

        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--nproc_per_node=1",
                "--master_port=0",
                str(SOURCE / "main.py"),
                str(SOURCE / "configs/generate.yaml"),
                "generation.positive_prompt.image_path="
                + json.dumps([str(source)], ensure_ascii=False),
                "generation.positive_prompt.prompts="
                + json.dumps([request["prompt"]], ensure_ascii=False),
                f"generation.seed={seed}",
                "generation.output.dir=output",
                "generation.batch_size=1",
                f"generation.resolution={sampling['resolution']}",
                f"diffusion.timesteps.sampling.steps={sampling['steps']}",
                f"diffusion.cfg.scale={sampling['cfg']}",
            ],
            cwd=work,
            check=True,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / "output" / f"0_turn0_rep0_seed{seed}.png", output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
