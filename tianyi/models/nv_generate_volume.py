"""Run the pinned NVIDIA MAISI sampler and save numbered NIfTI volumes."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
import torch
from huggingface_hub import hf_hub_download

from scripts.diff_model_infer import diff_model_infer

SOURCE = Path("/opt/tianyi/nv-generate")


def main(description, variant, denoiser, autoencoder):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.start < 0 or args.count < 1:
        parser.error("--start must be nonnegative and --count must be positive")

    torch.set_num_threads(8)
    configs = SOURCE / "configs"
    config = json.loads(
        (configs / f"config_maisi_diff_model_rflow-{variant}.json").read_text()
    )
    environment = json.loads(
        (configs / f"environment_maisi_diff_model_rflow-{variant}.json").read_text()
    )
    checkpoint = Path(hf_hub_download(**denoiser))
    decoder = hf_hub_download(**autoencoder)
    network_config = str(configs / "config_network_rflow.json")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as directory:
        work = Path(directory).resolve()
        environment.update(
            model_dir=str(checkpoint.parent),
            model_filename=checkpoint.name,
            trained_autoencoder_path=decoder,
            existing_ckpt_filepath=str(checkpoint),
            output_dir=str(work),
            modality_mapping_path=str(configs / "modality_mapping.json"),
        )
        environment_path = work / "environment.json"
        config_path = work / "generation.json"
        sampling = config["diffusion_unet_inference"]
        for position in range(args.start, args.start + args.count):
            sampling["random_seed"] = 42 + position
            environment["output_prefix"] = f"{position:04d}"
            config_path.write_text(json.dumps(config))
            environment_path.write_text(json.dumps(environment))
            (volume,) = diff_model_infer(
                str(environment_path), str(config_path), network_config, 1
            )
            image = nib.load(volume)
            pixels = np.asarray(image.dataobj)
            if (
                pixels.shape != tuple(sampling["dim"])
                or not np.allclose(image.header.get_zooms()[:3], sampling["spacing"])
                or not np.isfinite(pixels).all()
                or pixels.max() <= pixels.min()
            ):
                raise ValueError(f"Invalid NIfTI volume at position {position}")
            Path(volume).replace(args.output_dir / f"{position:04d}.nii.gz")
