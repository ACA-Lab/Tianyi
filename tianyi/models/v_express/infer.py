"""Generate a V-Express portrait video from an image, audio and V-Kps."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

from huggingface_hub import snapshot_download
from huggingface_hub.constants import HF_HOME

SOURCE = Path("/opt/tianyi/v-express")
BUFFALO = (
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
)
WEIGHTS = (
    "denoising_unet",
    "reference_net",
    "v_kps_guider",
    "audio_projection",
    "motion_module",
)


def face_models(cache):
    models = cache / "models/buffalo_l"
    models.mkdir(parents=True, exist_ok=True)
    if not (models / "det_10g.onnx").is_file():
        archive = cache / "buffalo_l.zip"
        urlretrieve(BUFFALO, archive)
        with ZipFile(archive) as bundle:
            for member in bundle.namelist():
                if member.endswith(".onnx"):
                    (models / Path(member).name).write_bytes(bundle.read(member))
    return cache


def checkpoints(cache):
    model = Path(
        snapshot_download(
            "tk93/V-Express",
            revision="b42f6b48d86fbe5a94bf1c4e8c95d6a1cfcd06d5",
            allow_patterns=[
                *(f"{weight}.bin" for weight in WEIGHTS),
                "model_ckpts/stable-diffusion-v1-5/unet/config.json",
            ],
        )
    )
    vae = snapshot_download(
        "stabilityai/sd-vae-ft-mse",
        revision="31f26fdeee1355a5c34592e401dd41e45d25a493",
        allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"],
    )
    audio = snapshot_download(
        "facebook/wav2vec2-base-960h",
        revision="22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
        allow_patterns=["*.json", "model.safetensors"],
    )
    return model, vae, audio, face_models(cache)


def generate(assets, image, audio, keypoints, seed, output):
    model, vae, audio_model, faces = assets
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    flags = {
        "unet_config_path": model
        / "model_ckpts/stable-diffusion-v1-5/unet/config.json",
        "vae_path": vae,
        "audio_encoder_path": audio_model,
        "insightface_model_path": faces,
        **{f"{weight}_path": model / f"{weight}.bin" for weight in WEIGHTS},
        "reference_image_path": Path(image).resolve(),
        "audio_path": Path(audio).resolve(),
        "kps_path": Path(keypoints).resolve(),
        "output_path": output,
        "retarget_strategy": "no_retarget",
        "dtype": "fp16",
        "device": "cuda",
        "gpu_id": 0,
        "test_stage": "stage_3",
        "image_width": 512,
        "image_height": 512,
        "fps": 30,
        "seed": seed,
        "num_inference_steps": 25,
        "guidance_scale": 3.5,
        "context_frames": 24,
        "context_overlap": 4,
        "reference_attention_weight": 0.95,
        "audio_attention_weight": 3.0,
        "num_pad_audio_frames": 2,
        "audio_embeddings_type": "global",
    }
    command = [sys.executable, "-u", str(SOURCE / "inference.py"), "--save_gpu_memory"]
    for name, value in flags.items():
        command.extend((f"--{name}", str(value)))
    subprocess.run(command, cwd=SOURCE, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image")
    group.add_argument("--requests", type=Path)
    parser.add_argument("--audio")
    parser.add_argument("--keypoints")
    parser.add_argument("--output")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if not (args.audio and args.keypoints and args.output):
            parser.error("--image requires --audio, --keypoints and --output")
        requests = [
            dict(
                image=args.image,
                audio=args.audio,
                keypoints=args.keypoints,
                seed=args.seed,
                output=args.output,
            )
        ]
    assets = checkpoints(Path(HF_HOME) / "v-express")
    for request in requests:
        generate(assets, **request)


if __name__ == "__main__":
    main()
