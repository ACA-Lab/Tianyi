"""Animate a portrait using speech and a sequence of facial keypoints."""

import argparse
import os
from pathlib import Path

import torch

from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.v_express.weights import checkpoints, face_models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--keypoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    set_precision()
    import inference

    model, vae, speech = checkpoints()
    options = [
        "--device",
        "mlu",
        "--unet_config_path",
        str(model / "model_ckpts/stable-diffusion-v1-5/unet/config.json"),
        "--denoising_unet_path",
        str(model / "denoising_unet.bin"),
        "--reference_net_path",
        str(model / "reference_net.bin"),
        "--v_kps_guider_path",
        str(model / "v_kps_guider.bin"),
        "--audio_projection_path",
        str(model / "audio_projection.bin"),
        "--motion_module_path",
        str(model / "motion_module.bin"),
        "--vae_path",
        vae,
        "--audio_encoder_path",
        speech,
        "--insightface_model_path",
        face_models(),
        "--reference_image_path",
        str(args.reference.resolve()),
        "--audio_path",
        str(args.audio.resolve()),
        "--kps_path",
        str(args.keypoints.resolve()),
        "--output_path",
        str(args.output.resolve()),
        "--seed",
        str(args.seed),
        "--retarget_strategy",
        "no_retarget",
        "--save_gpu_memory",
    ]
    os.chdir(Path(inference.__file__).parent)
    inference.main(options)


if __name__ == "__main__":
    main()
