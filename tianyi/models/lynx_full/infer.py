"""Generate identity-conditioned videos with ByteDance Lynx Full."""

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import snapshot_download
from infer import build_subject_info
from modules.common.inference_utils import VideoStyleInfo
from modules.full.lynx_infer import LynxWanInfer

from tianyi.models.lynx_full.face import face_models

NEGATIVE = (
    "Bright tones, overexposed, blurred background, static, subtitles, style, works, "
    "paintings, images, overall gray, worst quality, low quality, JPEG compression residue, "
    "ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, "
    "disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, "
    "many people in the background, walking backwards"
)


def load_model():
    adapter = Path(
        snapshot_download(
            "ByteDance/lynx",
            revision="2b5940ada0024c3147ec4c6cb6921f86133f407a",
            allow_patterns=["lynx_full/*.safetensors"],
        )
    )
    base = snapshot_download(
        "Wan-AI/Wan2.1-T2V-14B-Diffusers",
        revision="38ec498cb3208fb688890f8cc7e94ede2cbd7f68",
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "tokenizer/*",
            "text_encoder/*",
            "transformer/*",
            "vae/*",
        ],
    )
    os.environ["LYNX_SAFETY_MODEL"] = snapshot_download(
        "Falconsai/nsfw_image_detection",
        revision="96cb0d0342c7afb80cab76ecc58b265fa44da256",
        allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"],
    )
    safety = (
        Path(os.environ["OPENNSFW2_HOME"]) / ".opennsfw2/weights/open_nsfw_weights.h5"
    )
    if not safety.is_file():
        safety.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            "https://github.com/bhky/opennsfw2/releases/download/v0.1.0/open_nsfw_weights.h5",
            str(safety),
            hash_prefix="14ca261f48bdd88c1eecba96a761bd1579b523adae1b749b0a4ffd8b7ed8babe",
        )
    return LynxWanInfer(
        adapter_path=str(adapter / "lynx_full"),
        base_model_path=base,
        device="cuda:0",
        dtype="bf16",
    )


@torch.inference_mode()
def generate(pipe, request, work):
    subject = build_subject_info(request["image"], "cuda:0")
    style = VideoStyleInfo(
        style_name="lynx",
        num_frames=17,
        seed=request["seed"],
        guidance_scale=5.0,
        guidance_scale_i=2.0,
        num_inference_steps=20,
        width=832,
        height=480,
        prompt=request["prompt"],
        negative_prompt=NEGATIVE,
    )
    native = work / subject.name / f"lynx-fr17-s{style.seed}.mp4"
    native.unlink(missing_ok=True)
    pipe.generate_t2v(
        subject_info=subject,
        style_info=style,
        output_dir=str(work),
        ext="mp4",
        fps=16,
        ip_scale=1.0,
        ref_scale=1.0,
    )
    if not native.is_file():
        raise RuntimeError(f"Lynx did not save a video for {request['image']}")
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(native, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    args = parser.parse_args()
    requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    with face_models(), TemporaryDirectory() as temporary:
        pipe = load_model()
        for request in requests:
            generate(pipe, request, Path(temporary))


if __name__ == "__main__":
    main()
