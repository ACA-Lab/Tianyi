"""Reconstruct a clothed human mesh from a directory of reference views."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import snapshot_download
from inference_low_gpu import main as reconstruct

REPO_ID = "Co2y/UP2You"
REVISION = "10c5536bb56c28de82dc718affd002d0a9a46a52"


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    reference = args.input_dir.resolve()
    output = args.output_dir.resolve()
    checkpoint = Path(
        snapshot_download(
            REPO_ID,
            revision=REVISION,
            allow_patterns=[
                "pretrained_models/*",
                "human_models/models/smplx/SMPLX_NEUTRAL.npz",
                "human_models/smpl_data/*",
                "human_models/*segmentation.json",
            ],
        )
    )
    adapters = checkpoint / "pretrained_models"
    base = snapshot_download(
        "Manojb/stable-diffusion-2-1-base",
        revision="0094d483a120f3f33dafbd187ea4aa60d10de75c",
        allow_patterns=[
            "model_index.json",
            "feature_extractor/*",
            "scheduler/*",
            "tokenizer/*",
            "text_encoder/config.json",
            "text_encoder/model.safetensors",
            "unet/config.json",
            "unet/diffusion_pytorch_model.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
        ],
    )
    segmenter = snapshot_download(
        "ZhengPeng7/BiRefNet",
        revision="e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4",
        allow_patterns=["*.py", "*.json", "model.safetensors"],
    )

    with TemporaryDirectory() as directory:
        work = Path(directory)
        (work / "human_models").symlink_to(
            checkpoint / "human_models", target_is_directory=True
        )
        cwd = Path.cwd()
        os.chdir(work)
        try:
            reconstruct(
                base_model_path=base,
                normal_adapter_path=str(adapters / "normal_adapter.safetensors"),
                segment_model_name=segmenter,
                shape_predictor_path=str(adapters / "shape_predictor.pt"),
                feature_aggregator_path=str(adapters / "feature_aggregator.pt"),
                rgb_adapter_path=str(adapters / "rgb_adapter.safetensors"),
                data_dir=str(reference),
                output_dir=str(output),
                dtype=torch.float16,
                device=device,
            )
        finally:
            os.chdir(cwd)


if __name__ == "__main__":
    main()
