"""Generate LongVie2 clips from a start image, depth and pointmap controls."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image

CONFIG = Path(__file__).with_name("config.json")
SIZE = (640, 352)
FRAMES = 81
FPS = 16


def load_pipeline(config, device="cuda", vram_limit=None, persistent_params=None):
    # Query the CUDA budget before loading the checkpoints into host memory.
    if vram_limit is None and persistent_params is None:
        vram_limit = torch.cuda.mem_get_info()[0] / 1024**3
    from diffsynth.pipelines.wan_video_new_longvie import LongViePipeline, ModelConfig

    base = Path(snapshot_download(**config["base"]))
    tokenizer = ModelConfig(path=str(base / "google/umt5-xxl"))
    weights = Path(snapshot_download(**config["weights"]))
    shards = [
        str(path)
        for path in sorted(base.glob("diffusion_pytorch_model-*-of-00007.safetensors"))
    ]
    checkpoint_names = (
        "models_t5_umt5-xxl-enc-bf16.pth",
        "Wan2.1_VAE.pth",
        "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
    )
    pipe = LongViePipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        use_usp=False,
        model_configs=[
            ModelConfig(path=shards, offload_device="cpu"),
            *(
                ModelConfig(path=str(base / name), offload_device="cpu")
                for name in checkpoint_names
            ),
        ],
        redirect_common_files=False,
        tokenizer_config=tokenizer,
        control_weight_path=str(weights / "control.safetensors"),
        dit_weight_path=str(weights / "dit.safetensors"),
        ring_degree=1,
        ulysses_degree=1,
    )
    if persistent_params is None:
        pipe.enable_vram_management(vram_limit=vram_limit, vram_buffer=4)
    else:
        pipe.enable_vram_management(num_persistent_param_in_dit=persistent_params)
    return pipe


def control_frames(path):
    import decord

    reader = decord.VideoReader(str(path))
    if len(reader) != FRAMES:
        raise ValueError(f"Expected {FRAMES} frames in {path}, found {len(reader)}")
    return [Image.fromarray(frame.asnumpy()).resize(SIZE) for frame in reader]


def generate(
    requests, steps, *, device="cuda", vram_limit=None, persistent_params=None
):
    config = json.loads(CONFIG.read_text())
    pipe = load_pipeline(config, device, vram_limit, persistent_params)
    from diffsynth import save_video

    for request in requests:
        with Image.open(request["image"]) as source:
            image = source.convert("RGB").resize(SIZE)
        video, _ = pipe(
            input_image=image,
            prompt=request["prompt"],
            negative_prompt=config["negative_prompt"],
            seed=request["seed"],
            tiled=False,
            width=SIZE[0],
            height=SIZE[1],
            num_frames=FRAMES,
            dense_video=control_frames(request["depth"]),
            sparse_video=control_frames(request["track"]),
            history=[],
            noise=None,
            num_inference_steps=steps,
        )
        destination = Path(request["output"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        save_video(video, str(destination), fps=FPS, quality=10)


def main(*, device="cuda", persistent_params=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()
    generate(
        json.loads(args.requests.read_text()),
        args.steps,
        device=device,
        persistent_params=persistent_params,
    )


if __name__ == "__main__":
    main()
