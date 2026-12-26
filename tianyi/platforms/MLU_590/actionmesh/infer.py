"""Reconstruct an animated mesh from a video or a directory of frames on MLU590."""

import argparse
import sys
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from tianyi.platforms.MLU_590.precision import set_precision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    for module in ("xformers", "deepspeed", "transformer_engine"):
        sys.modules[module] = None

    from actionmesh.io.mesh_io import save_deformation, save_meshes
    from actionmesh.io.video_input import load_frames
    from actionmesh.pipeline import ActionMeshPipeline

    from tianyi.models.actionmesh.infer import CONFIGS, download_checkpoints

    frames = args.input.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    set_precision()
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    with TemporaryDirectory() as directory:
        triposg = download_checkpoints(Path(directory) / "pretrained_weights")
        with chdir(directory):
            pipeline = ActionMeshPipeline(
                config_name="actionmesh_lowram.yaml",
                config_dir=CONFIGS,
                dtype=torch.bfloat16,
                lazy_loading=True,
            )
            pipeline.cfg.model.image_encoder.pretrained_dino_feature_extractor = str(
                triposg / "feature_extractor_dinov2"
            )
            pipeline.to("mlu")
            meshes = pipeline(
                input=load_frames(path=str(frames), max_frames=31), seed=args.seed
            )
            save_meshes(meshes, output_dir=str(output))
            save_deformation(meshes, path=str(output / "deformations"))


if __name__ == "__main__":
    main()
