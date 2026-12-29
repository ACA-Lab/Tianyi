"""Generate a video from a reference face and a text prompt with ConsisID."""

import argparse
from pathlib import Path

import torch
from diffusers import ConsisIDPipeline
from diffusers.pipelines.consisid.consisid_utils import (
    prepare_face_models,
    process_face_embeddings_infer,
)
from diffusers.utils import export_to_video
from huggingface_hub import snapshot_download

REPO = "BestWishYsh/ConsisID-preview"
REVISION = "950bc3f0902db44799e223a12ad972f9c52b341d"


def face_conditions(model, reference, device="cuda"):
    helper, recognition, clip, analysis, mean, std = prepare_face_models(
        model, device=device, dtype=torch.bfloat16
    )
    identity, features, image, keypoints = process_face_embeddings_infer(
        helper,
        clip,
        recognition,
        mean,
        std,
        analysis,
        device,
        torch.bfloat16,
        str(reference),
        is_align_face=True,
    )
    return dict(
        image=image, id_cond=identity, id_vit_hidden=features, kps_cond=keypoints
    )


@torch.inference_mode()
def generate(
    reference, prompt, seed, output, *, device=None, generator_device="cuda:0"
):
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
    conditions = face_conditions(model, reference, device or "cuda")
    pipeline = ConsisIDPipeline.from_pretrained(
        model, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipeline.enable_model_cpu_offload(device=device)
    frames = pipeline(
        **conditions,
        prompt=prompt,
        num_frames=49,
        num_inference_steps=50,
        guidance_scale=6.0,
        use_dynamic_cfg=False,
        generator=torch.Generator(generator_device).manual_seed(seed),
    ).frames[0]
    output.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(frames, str(output), fps=8)


def main(*, run=generate):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.reference, args.prompt, args.seed, args.output)


if __name__ == "__main__":
    main()
