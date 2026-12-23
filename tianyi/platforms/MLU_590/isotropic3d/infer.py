"""Optimize an image-conditioned Isotropic3D scene and render its turntable."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

import yaml
from huggingface_hub import hf_hub_download

SOURCE = Path("/opt/tianyi/isotropic3d")
CHECKPOINT = {
    "repo_id": "pkunliu/Isotropic3D",
    "revision": "08df2c11f7ed54cac76f3b0b8375cb4108725fbf",
    "filename": "isotropic3d.ckpt",
}
CLIP = {
    "repo_id": "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
    "revision": "1c2b8495b28150b8a4922ee1c8edee224c284c0c",
    "filename": "open_clip_pytorch_model.bin",
}


def optimize(image, output, steps, seed, guidance_transition):
    checkpoint = hf_hub_download(**CHECKPOINT)
    guidance = yaml.safe_load(Path(__file__).with_name("guidance.yaml").read_text())
    guidance["model"]["params"]["cond_stage_config"]["params"]["version"] = (
        hf_hub_download(**CLIP)
    )
    output.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="isotropic3d-", dir=output))
    guidance_config = run / "guidance.yaml"
    guidance_config.write_text(yaml.safe_dump(guidance))
    subprocess.run(
        [
            sys.executable,
            str(SOURCE / "launch.py"),
            "--config",
            str(SOURCE / "configs/isotropic3d-shading.yaml"),
            "--train",
            "--gpu",
            "0",
            f"exp_root_dir={run}",
            f"system.guidance.pretrained_model_name_or_path={checkpoint}",
            f"system.guidance.pretrained_config={guidance_config}",
            f"system.guidance.cond_image_path={image}",
            f"trainer.max_steps={steps}",
            f"system.material.ambient_only_steps={steps // 2}",
            f"system.guidance.min_step_percent=[0,0.98,0.02,{guidance_transition}]",
            f"system.guidance.max_step_percent=[0,0.98,0.50,{guidance_transition}]",
            f"seed={seed}",
        ],
        cwd=SOURCE,
        check=True,
    )
    (video,) = run.glob(f"test/*/save/it{steps}-test-rgb.mp4")
    shutil.copyfile(video, output / "turntable.mp4")
    return video.parent.parent / "ckpts/last.ckpt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/isotropic3d"))
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--guidance-transition", type=int, default=8000)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    checkpoint = optimize(
        args.image.resolve(),
        args.output_dir.resolve(),
        args.steps,
        args.seed,
        args.guidance_transition,
    )
    print(checkpoint)


if __name__ == "__main__":
    main()
