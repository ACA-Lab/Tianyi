"""Generate an animated mesh sequence from a video or directory of frames."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from actionmesh.io.mesh_io import save_deformation, save_meshes
from actionmesh.io.video_input import load_frames
from actionmesh.pipeline import ActionMeshPipeline
from huggingface_hub import snapshot_download

CONFIGS = "/opt/tianyi/actionmesh/actionmesh/configs"


def download_checkpoints(directory):
    actionmesh = Path(
        snapshot_download(
            "facebook/ActionMesh",
            revision="0dfb1f7c101f585af423e9519aa253b4b87644cd",
            allow_patterns=["config.json", "autoencoder/*", "denoiser/*"],
        )
    )
    triposg = Path(
        snapshot_download(
            "VAST-AI/TripoSG",
            revision="2c1c516d22d58db486a058d98d31bb6177344e06",
            allow_patterns=[
                "model_index.json",
                "feature_extractor_dinov2/*",
                "image_encoder_dinov2/*",
                "scheduler/*",
                "transformer/*",
                "vae/*",
            ],
        )
    )
    rmbg = Path(
        snapshot_download(
            "briaai/RMBG-1.4",
            revision="2ceba5a5efaec153162aedea169f76caf9b46cf8",
            allow_patterns=["*.json", "*.py", "model.safetensors"],
        )
    )
    paths = {
        "ActionMesh": actionmesh,
        "TripoSG": triposg,
        "dinov2": triposg / "image_encoder_dinov2",
        "RMBG": rmbg,
    }
    directory.mkdir()
    for name, path in paths.items():
        (directory / name).symlink_to(path, target_is_directory=True)
    return triposg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    frames = args.input.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)

    with TemporaryDirectory() as directory:
        triposg = download_checkpoints(Path(directory) / "pretrained_weights")
        previous = Path.cwd()
        os.chdir(directory)
        try:
            pipeline = ActionMeshPipeline(
                config_name="actionmesh_lowram.yaml",
                config_dir=CONFIGS,
                dtype=torch.bfloat16,
                lazy_loading=True,
            )
            pipeline.cfg.model.image_encoder.pretrained_dino_feature_extractor = str(
                triposg / "feature_extractor_dinov2"
            )
            pipeline.to("cuda")
            meshes = pipeline(
                input=load_frames(path=str(frames), max_frames=31), seed=args.seed
            )
            save_meshes(meshes, output_dir=str(output))
            save_deformation(meshes, path=str(output / "deformations"))
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    main()
