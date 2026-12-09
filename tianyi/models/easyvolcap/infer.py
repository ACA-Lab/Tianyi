"""Render a held-out DTU view with EasyVolcap ENeRFi."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download

SOURCE = Path("/opt/tianyi/easyvolcap")


def render(scene, output, source_count, target_index, ratio, *, render_command=None):
    if render_command is None:
        render_command = [str(Path(__file__).with_name("_render.py"))]
    weights = hf_hub_download(
        "dylanebert/EasyVolcap",
        "enerfi_dtu.npz",
        revision="b49fa530f4dcde8de53b3e8295773bbf173ec5ca",
    )
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as directory:
        work = Path(directory)
        (work / "configs").symlink_to(SOURCE / "configs", target_is_directory=True)
        trained = work / "trained"
        trained.mkdir()
        (trained / "latest.npz").symlink_to(weights)
        render_dir = work / "render"
        subprocess.run(
            [
                sys.executable,
                *render_command,
                "-t",
                "test",
                "-c",
                "configs/exps/enerfi/enerfi_dtu.yaml,configs/specs/eval.yaml",
                "exp_name=enerfi_dtu",
                f"runner_cfg.trained_model={trained}",
                f"val_dataloader_cfg.sampler_cfg.frame_sample={target_index},{target_index + 1},1",
                "val_dataloader_cfg.sampler_cfg.view_sample=0,1,1",
                f"val_dataloader_cfg.dataset_cfg.view_sample=0,{target_index + 1},1",
                f"val_dataloader_cfg.dataset_cfg.src_view_sample=0,{source_count},1",
                "val_dataloader_cfg.dataset_cfg.closest_using_t=False",
                "val_dataloader_cfg.dataset_cfg.meta_roots=[]",
                f"val_dataloader_cfg.dataset_cfg.data_roots=[{scene}]",
                "val_dataloader_cfg.dataset_cfg.force_sparse_view=True",
                "val_dataloader_cfg.dataset_cfg.dist_opt_K=False",
                f"val_dataloader_cfg.dataset_cfg.ratio={ratio}",
                "fix_random=True",
                "deterministic=True",
                "runner_cfg.evaluator_cfg.type=RenderCapture",
                "runner_cfg.evaluator_cfg.compute_metrics=[]",
                f"runner_cfg.visualizer_cfg.result_dir={render_dir}",
            ],
            cwd=work,
            check=True,
        )
        result = render_dir / "enerfi_dtu"
        (image,) = (result / "RENDER").glob(f"frame*_camera{target_index:04d}.png")
        shutil.copyfile(image, output / "render.png")
        shutil.copyfile(result / "render_arrays.npz", output / "render_arrays.npz")


def main(*, render_command=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene", type=Path, required=True, help="Prepared EasyVolcap scene"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/easyvolcap"))
    parser.add_argument("--source-count", type=int, default=3)
    parser.add_argument("--target-index", type=int, default=3)
    parser.add_argument("--ratio", type=float, default=0.25)
    args = parser.parse_args()
    if not 0 < args.source_count <= args.target_index:
        parser.error("The target index must be outside the source camera range")
    render(
        args.scene.resolve(),
        args.output_dir.resolve(),
        args.source_count,
        args.target_index,
        args.ratio,
        render_command=render_command,
    )


if __name__ == "__main__":
    main()
