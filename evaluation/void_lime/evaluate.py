"""Download and score the author-provided VOID lime example."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from urllib.request import urlopen

FIXTURE_URL = "https://raw.githubusercontent.com/netflix/void-model/e3914f8f551dd4b880661991fd6b28cd1699a97a/sample/lime"
FIXTURE = {
    "input_video.mp4": "0efabfbfc85bf29d11ac0f734eccf5dc824c511333c15953b73d3e357d7d9a87",
    "quadmask_0.mp4": "00a01b7fb47107edcbfd5a036d6d7b1097ea8624df9c2440d184ddfa90a8bdd5",
    "prompt.json": "670a025f9bb2e70ec7280cdac898de24437110135134ddd10fc14a40fdebeb52",
}
SOURCE_FRAMES = 46


def prepare(work_dir):
    lime = work_dir / "lime"
    lime.mkdir(parents=True, exist_ok=True)
    for name, sha256 in FIXTURE.items():
        destination = lime / name
        if (
            destination.is_file()
            and hashlib.sha256(destination.read_bytes()).hexdigest() == sha256
        ):
            continue
        with urlopen(f"{FIXTURE_URL}/{name}", timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != sha256:
            raise ValueError(f"Unexpected contents for the author fixture {name}.")
        destination.write_bytes(content)


def score(work_dir, tensor_path):
    import torch
    from config.quadmask_cogvideox import get_config
    from videox_fun.utils.utils import get_video_mask_input

    cfg = get_config()
    size = tuple(int(x) for x in cfg.data.sample_size.split("x"))
    video, mask, prompt, _ = get_video_mask_input(
        "lime",
        data_rootdir=str(work_dir),
        sample_size=size,
        keep_fg_ids=[-1],
        max_video_length=cfg.data.max_video_length,
        temporal_window_size=cfg.video_model.temporal_window_size,
        use_quadmask=cfg.video_model.use_quadmask,
        dilate_width=cfg.data.dilate_width,
        apply_temporal_padding=True,
    )
    generated = torch.load(tensor_path, map_location="cpu", weights_only=True)
    if generated.shape != video.shape:
        raise ValueError(f"Expected generated frames shaped {tuple(video.shape)}.")
    source = video[0, :, :SOURCE_FRAMES].permute(1, 2, 3, 0).float()
    output = generated[0, :, :SOURCE_FRAMES].permute(1, 2, 3, 0).float()
    # The native loader inverts the mask, so zero selects the source's keep class.
    keep = mask[0, 0, :SOURCE_FRAMES] == 0
    delta = output - source
    keep_mse = float(delta.square()[keep].mean())
    if not math.isfinite(keep_mse):
        raise ValueError("Background MSE must be finite.")
    return {
        "metric": "void_lime_background_keep_psnr_db_1clip_proxy",
        "prompt": prompt,
        "source_frames_scored": SOURCE_FRAMES,
        "padding_frames_excluded": generated.shape[2] - SOURCE_FRAMES,
        "keep_pixel_fraction": float(keep.float().mean()),
        "keep_psnr_db": 10 * math.log10(1 / keep_mse) if keep_mse else math.inf,
        "keep_mae_rgb_0_1": float(delta.abs()[keep].mean()),
        "edit_region_mae_rgb_0_1": float(delta.abs()[~keep].mean()),
        "edit_changed_fraction_threshold_8_over_255": float(
            (delta.abs().max(dim=-1).values > 8 / 255)[~keep].float().mean()
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "score"])
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--tensor", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.work_dir)
    else:
        if args.tensor is None:
            parser.error("score requires --tensor")
        metrics = json.dumps(score(args.work_dir, args.tensor), indent=2)
        (args.work_dir / "metrics.json").write_text(metrics + "\n")
        print(metrics)


if __name__ == "__main__":
    main()
