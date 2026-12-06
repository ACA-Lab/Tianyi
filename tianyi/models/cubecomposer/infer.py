"""Generate 3K panoramas with CubeComposer from prepared ODVista360 inputs."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

SOURCE = Path("/opt/tianyi/cubecomposer")
BASE = "Wan-AI/Wan2.2-TI2V-5B"
BASE_REVISION = "921dbaf3f1674a56f47e83fb80a34bac8a8f203e"
MODEL = "TencentARC/CubeComposer"
MODEL_REVISION = "79f68ca2c7ee161ee0b33419cc0a5d9f300201a9"
OFFICIAL_TRAJECTORY = SOURCE / "assets/trajectory_rotation_fov90_2wp_20samples.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--trajectory", type=Path, default=OFFICIAL_TRAJECTORY)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    trajectory = json.loads(args.trajectory.read_text())
    samples = trajectory["trajectories"]
    for index, sample in enumerate(samples):
        sample["seed"] = args.seed + index
    base = snapshot_download(
        BASE,
        revision=BASE_REVISION,
        allow_patterns=[
            "diffusion_pytorch_model-*.safetensors",
            "models_t5_umt5-xxl-enc-bf16.pth",
            "Wan2.2_VAE.pth",
            "google/umt5-xxl/*",
        ],
    )
    model = (
        Path(
            snapshot_download(
                MODEL, revision=MODEL_REVISION, allow_patterns=["cubecomposer-3k/*"]
            )
        )
        / "cubecomposer-3k"
    )
    with TemporaryDirectory() as scratch:
        work = Path(scratch)
        cache = work / BASE
        cache.parent.mkdir()
        cache.symlink_to(base, target_is_directory=True)

        path = work / "trajectory.json"
        path.write_text(json.dumps(trajectory))
        order = work / "sample_order.json"
        order.write_text(
            json.dumps({"video_ids": [sample["video_id"] for sample in samples]})
        )
        subprocess.run(
            [
                sys.executable,
                SOURCE / "run.py",
                "--base_model_path",
                work,
                "--args_json",
                model / "args.json",
                "--checkpoint_path",
                model / "model.safetensors",
                "--odv_root_dir",
                args.data_root.resolve(),
                "--output_dir",
                args.output_dir.resolve(),
                "--num_samples",
                str(len(samples)),
                "--num_inference_steps",
                "15",
                "--cfg_scale",
                "5.0",
                "--save_video_format",
                "mp4",
                "--test_mode",
                "3k",
                "--trajectory_file",
                path,
            ],
            cwd=SOURCE,
            env={**os.environ, "CUBECOMPOSER_SAMPLE_ORDER_JSON": str(order)},
            check=True,
        )


if __name__ == "__main__":
    main()
