"""Generate a colored One-2-3-45 mesh from an input image."""

import argparse
import os
import random
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

SOURCE = Path("/opt/tianyi/one2345")
REPO = "One-2-3-45/code"
REVISION = "81185440fc587e87e6392a34dd050717b0323c24"
ELEVATION = "elevation_estimate/utils/weights/indoor_ds_new.ckpt"
RECONSTRUCTION = "SparseNeuS_demo_v1/exp/lod0/checkpoints/ckpt_215000.pth"


def generate_views(
    image, output, seed, checkpoint, *, device="cuda:0", prepare_model=None
):
    import numpy as np
    import run
    import torch
    from PIL import Image

    torch.set_num_threads(4)
    os.environ["ONE2345_ELEVATION_CHECKPOINT"] = str(checkpoint / ELEVATION)
    model = run.init_model(
        device, str(checkpoint / "zero123-xl.ckpt"), half_precision=True
    )["turncam"]
    if prepare_model is not None:
        prepare_model(model, seed)
    sam = run.sam_init(0, checkpoint=str(checkpoint / "sam_vit_h_4b8939.pth"))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.get_device_module(torch.device(device)).manual_seed_all(seed)
    with Image.open(image) as original:
        prepared = run.preprocess(sam, original)
    prepared.save(output / "preprocessed.png")
    elevation, _ = run.stage1_run(
        model, device, str(output), prepared, scale=3, ddim_steps=75
    )
    run.stage2_run(model, device, str(output), elevation, scale=3, stage2_steps=50)


def reconstruct(output, checkpoint):
    source = SOURCE / "reconstruction"
    with TemporaryDirectory() as directory:
        work = Path(directory)
        checkpoints = work / "exp/lod0/checkpoints"
        checkpoints.mkdir(parents=True)
        (checkpoints / "ckpt_215000.pth").symlink_to(checkpoint / RECONSTRUCTION)
        subprocess.run(
            [
                sys.executable,
                source / "exp_runner_generic_blender_val.py",
                "--specific_dataset_name",
                output,
                "--mode",
                "export_mesh",
                "--conf",
                source / "confs/one2345_lod0_val_demo.conf",
                "--resolution",
                "128",
            ],
            cwd=work,
            check=True,
        )
    if not (output / "mesh.ply").is_file():
        raise FileNotFoundError(output / "mesh.ply")


def main(*, views_module="tianyi.models.one2345._views"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    checkpoint = Path(
        snapshot_download(
            REPO,
            revision=REVISION,
            allow_patterns=[
                "zero123-xl.ckpt",
                "sam_vit_h_4b8939.pth",
                ELEVATION,
                RECONSTRUCTION,
            ],
        )
    )
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        views_module,
        args.image.resolve(),
        output,
        str(args.seed),
        checkpoint,
    ]
    subprocess.run(command, cwd=SOURCE, check=True)
    reconstruct(output, checkpoint)


if __name__ == "__main__":
    main()
