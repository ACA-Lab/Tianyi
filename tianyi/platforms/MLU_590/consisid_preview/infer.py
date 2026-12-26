"""Generate a video from a reference face and a text prompt with ConsisID."""

import argparse
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from tianyi.platforms.MLU_590.precision import set_precision

from .face import face_sessions

REPO = "BestWishYsh/ConsisID-preview"
REVISION = "950bc3f0902db44799e223a12ad972f9c52b341d"


def face_conditions(model, reference):
    from diffusers.pipelines.consisid.consisid_utils import (
        prepare_face_models,
        process_face_embeddings_infer,
    )

    helper, recognition, clip, analysis, mean, std = prepare_face_models(
        model, device="mlu:0", dtype=torch.bfloat16
    )
    identity, features, image, keypoints = process_face_embeddings_infer(
        helper,
        clip,
        recognition,
        mean,
        std,
        analysis,
        "mlu:0",
        torch.bfloat16,
        str(reference),
        is_align_face=True,
    )
    return dict(
        image=image, id_cond=identity, id_vit_hidden=features, kps_cond=keypoints
    )


def generate(reference, prompt, seed, output):
    # EVA should use native PyTorch kernels on MLU.
    sys.modules.update(
        deepspeed=None, transformer_engine=None, xformers=None, apex=None
    )
    from diffusers import ConsisIDPipeline
    from diffusers.utils import export_to_video

    model = snapshot_download(
        REPO,
        revision=REVISION,
        allow_patterns=[
            "model_index.json",
            "face_encoder/EVA02_CLIP_L_336_psz14_s6B.pt",
            "face_encoder/detection_Resnet50_Final.pth",
            "face_encoder/parsing_bisenet.pth",
            "face_encoder/models/antelopev2/*.onnx",
            "scheduler/*",
            "text_encoder/*",
            "tokenizer/*",
            "transformer/*",
            "vae/*",
        ],
    )
    set_precision()
    with face_sessions():
        conditions = face_conditions(model, reference)
    pipeline = ConsisIDPipeline.from_pretrained(
        model, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipeline.enable_model_cpu_offload(device=torch.device("mlu:0"))
    with torch.inference_mode():
        frames = pipeline(
            **conditions,
            prompt=prompt,
            num_frames=49,
            num_inference_steps=50,
            guidance_scale=6.0,
            use_dynamic_cfg=False,
            generator=torch.Generator("mlu:0").manual_seed(seed),
        ).frames[0]
    output.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(frames, str(output), fps=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(4)
    generate(args.reference, args.prompt, args.seed, args.output)


if __name__ == "__main__":
    main()
