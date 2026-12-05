"""Render target cameras and reshoot a video with Vista4D."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

SOURCE = Path("/opt/tianyi/vista4d")
BASE = "Wan-AI/Wan2.1-T2V-14B"
BASE_REVISION = "a064a6c71f5be440641209c07bf2a5ce7a2ff5e4"
MODEL = "Eyeline-Labs/Vista4D"
REVISION = "3d0fe1be36c1dbc82fd168c860c1e5a2638b7ead"
CHECKPOINT_DIR = "384p49_step=30000"
BASE_FILES = (
    "diffusion_pytorch_model*.safetensors",
    "models_t5_umt5-xxl-enc-bf16.pth",
    "Wan2.1_VAE.pth",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--reconstruction-dir", required=True, type=Path)
    parser.add_argument("--camera-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    output = args.output_dir.resolve()
    render = output / "render_384p"
    render.mkdir(parents=True, exist_ok=True)
    resolution = ["--height", "384", "--width", "672"]
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.preprocess.render_eval",
            "--metadata_path",
            str(args.metadata.resolve()),
            "--recon_and_seg_folder",
            str(args.reconstruction_dir.resolve()),
            "--cam_folder",
            str(args.camera_dir.resolve()),
            "--output_folder",
            str(render),
            "--render_only_necessary",
            *resolution,
        ],
        cwd=SOURCE,
        check=True,
    )

    base = Path(
        snapshot_download(
            BASE,
            revision=BASE_REVISION,
            allow_patterns=[*BASE_FILES, "google/umt5-xxl/*"],
        )
    )
    model = (
        Path(
            snapshot_download(
                MODEL, revision=REVISION, allow_patterns=[f"{CHECKPOINT_DIR}/*"]
            )
        )
        / CHECKPOINT_DIR
    )

    with TemporaryDirectory() as work:
        base_name = BASE.split("/")[1]
        (Path(work) / base_name).symlink_to(base, target_is_directory=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.inference.inference_eval",
                "--model_id_with_origin_paths",
                ",".join(f"{base_name}:{pattern}" for pattern in BASE_FILES),
                "--tokenizer_id_with_origin_path",
                f"{base_name}:google/*",
                "--local_model_folder",
                work,
                "--vista4d_checkpoint",
                str(model / "dit.pth"),
                "--vista4d_config_path",
                str(model / "config.yaml"),
                "--eval_data_folder",
                str(render),
                "--eval_data_csv",
                str(args.metadata.resolve()),
                "--output_folder",
                str(output / "videos"),
                "--num_frames",
                "49",
                "--vram_limit",
                "20",
                *resolution,
            ],
            cwd=SOURCE,
            check=True,
        )


if __name__ == "__main__":
    main()
