import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from PIL import Image
from tooncomposer import ToonComposer, get_base_model_paths, save_video

MODEL_REVISION = "a166c2c0f0755af6b1876586739e818e92e5c44f"
WAN_REVISION = "6b73f84e66371cdfe870c72acd6826e1d61cf279"


def load_model(device="cuda"):
    model_dir = Path(
        snapshot_download(
            "TencentARC/ToonComposer",
            revision=MODEL_REVISION,
            allow_patterns=["480p/config.json", "480p/tooncomposer.ckpt"],
        )
    )
    config = json.loads((model_dir / "480p/config.json").read_text())
    base = config["base_model_name"]
    paths = get_base_model_paths(base, format="dict", model_root="")
    files = [*paths.pop("dit"), *paths.values()]
    model_root = snapshot_download(
        f"Wan-AI/{base}",
        revision=WAN_REVISION,
        allow_patterns=[*files, "google/umt5-xxl/*"],
    )
    config.update(
        model_root=model_root, checkpoint_path=str(model_dir / "480p/tooncomposer.ckpt")
    )
    model = ToonComposer(**config).eval()
    model.pipe.device = device
    model.pipe.enable_vram_management(num_persistent_param_in_dit=0)
    # The VRAM manager wraps modules, so it leaves this bare parameter on the CPU.
    identifier = model.pipe.dit.sequence_cond_identifier
    identifier.data = identifier.data.to(device=device, dtype=model.pipe.torch_dtype)
    return model


def condition_video(
    keyframes, num_frames, height, width, sketch=False, *, device="cuda"
):
    video = torch.zeros((1, 3, num_frames, height, width), device=device)
    mask = torch.zeros((1, num_frames), device=device)
    for frame, path in keyframes:
        with Image.open(path) as image:
            pixels = np.array(image.convert("RGB"))
        tensor = torch.from_numpy(pixels).permute(2, 0, 1).float() / 127.5 - 1
        if sketch:
            tensor = -tensor
        h, w = tensor.shape[-2:]
        new_h, new_w = (
            (height, int(w * (height / h)))
            if h / w < height / width
            else (int(h * (width / w)), width)
        )
        tensor = F.interpolate(
            tensor[None].to(device), size=(new_h, new_w), mode="bilinear"
        )
        top, left = (new_h - height) // 2, (new_w - width) // 2
        video[:, :, frame] = tensor[:, :, top : top + height, left : left + width]
        mask[:, frame] = 1
    return video, mask


def save_condition(tensor, path):
    pixels = (tensor.permute(1, 2, 0).cpu().numpy() + 1) * 127.5
    Image.fromarray(pixels.clip(0, 255).astype(np.uint8)).save(path)


def generate(model, image, sketches, prompt, seed, output_dir, num_frames=33):
    height, width = model.height, model.width
    indices = [index for index, _ in sketches]
    if (
        num_frames < 5
        or num_frames % 4 != 1
        or any(not 0 <= index < num_frames for index in indices)
        or len(indices) != len(set(indices))
    ):
        raise ValueError(
            "Use 4n+1 frames and distinct sketch indices within the video."
        )
    device = model.pipe.device
    rgb, rgb_mask = condition_video(
        [(0, image)], num_frames, height, width, device=device
    )
    ink, ink_mask = condition_video(
        sketches, num_frames, height, width, sketch=True, device=device
    )
    dtype = model.pipe.torch_dtype
    with torch.inference_mode(), torch.autocast(device, dtype=dtype):
        generated = model.pipe(
            prompt=[prompt],
            negative_prompt=[model.negative_prompt],
            seed=seed,
            num_frames=num_frames,
            height=height,
            width=width,
            tiled=True,
            num_inference_steps=model.test_sampling_steps,
            sequence_cond_residual_scale=model.test_sequence_cond_residual_scale,
            cfg_scale=5.0,
            input_condition_video=rgb.to(dtype),
            input_condition_preserved_mask=rgb_mask.to(dtype),
            input_condition_video_sketch=ink.to(dtype),
            input_condition_preserved_mask_sketch=ink_mask.to(dtype),
            sketch_local_mask=torch.ones(
                (1, 1, num_frames, height, width), device=device, dtype=dtype
            ),
        )
    frames = model.pipe.tensor2video(generated[0].cpu())
    if len(frames) != num_frames:
        raise ValueError(f"Expected {num_frames} frames, got {len(frames)}.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_video(frames, str(output_dir / "generated.mp4"), fps=20)
    save_condition(rgb[0, :, 0], output_dir / "processed_start.png")
    for index in indices:
        save_condition(
            -ink[0, :, index], output_dir / f"processed_sketch_{index:02d}.png"
        )
    for index in sorted({0, *indices}):
        frames[index].save(output_dir / f"frame_{index:02d}.png")


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(
        description="Generate a ToonComposer clip from an RGB frame and timed sketches."
    )
    parser.add_argument(
        "--requests",
        type=Path,
        help="JSON array of inference requests for one model load",
    )
    parser.add_argument("--image", type=Path)
    parser.add_argument(
        "--sketch", action="append", nargs=2, metavar=("FRAME", "PATH"), default=[]
    )
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-frames", type=int, default=33)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = json.loads(args.requests.read_text())
    else:
        if (
            args.image is None
            or args.prompt is None
            or args.output_dir is None
            or not args.sketch
        ):
            parser.error(
                "Provide --requests or --image, --sketch, --prompt and --output-dir."
            )
        requests = [
            dict(
                image=args.image,
                sketches=[(int(index), path) for index, path in args.sketch],
                prompt=args.prompt,
                seed=args.seed,
                output_dir=args.output_dir,
                num_frames=args.num_frames,
            )
        ]
    model = load_model(device)
    for request in requests:
        generate(model, **request)


if __name__ == "__main__":
    main()
