"""Score paired frame similarity and PyTorch-FID for ODVista360."""

import json
from pathlib import Path

from evaluation.odvista360.inputs import video_ids
from evaluation.vbench_i2v._judge_assets import REPO, REVISION

OUTPUT = Path("/outputs")


def score(device):
    import clip
    import lpips
    import numpy as np
    import torch
    import torch.nn.functional as F
    from decord import VideoReader, cpu
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from pytorch_fid.fid_score import calculate_frechet_distance
    from pytorch_fid.inception import InceptionV3
    from torchvision.transforms import Compose, InterpolationMode, Resize, ToTensor

    torch.manual_seed(42)
    device = torch.device(device)
    checkpoint = hf_hub_download(REPO, "clip_model/ViT-B-32.pt", revision=REVISION)
    clip_model, clip_input = clip.load(checkpoint, device=device, jit=False)
    clip_model.eval()
    lpips_model = (
        lpips.LPIPS(net="alex", version="0.1", verbose=False).to(device).eval()
    )
    fid_model = (
        InceptionV3([3], resize_input=True, normalize_input=True).to(device).eval()
    )
    to_tensor = ToTensor()
    lpips_input = Compose(
        [
            Resize((256, 512), interpolation=InterpolationMode.BICUBIC, antialias=True),
            to_tensor,
        ]
    )

    pairs, generated_features, reference_features = [], [], []
    for position, video_id in enumerate(video_ids()):
        sample = OUTPUT / "generated/generated_videos" / f"sample_{position:03d}"
        info = json.loads((sample / "generation_info.json").read_text())
        generated = VideoReader(
            str(sample / "generated_equirectangular.mp4"), ctx=cpu(0), num_threads=1
        )
        paths = sorted((OUTPUT / "dataset/test/HR" / video_id).glob("*.png"))
        if info["video_id"] != video_id or len(generated) != 27 or len(paths) != 100:
            raise ValueError(f"Unexpected generated or reference video for {video_id}")

        generated_frames, reference_frames = [], []
        start = (42 + position) % 75
        for index, path in enumerate(paths[start : start + 27]):
            gen = Image.fromarray(generated[index].asnumpy()).convert("RGB")
            ref = Image.open(path).convert("RGB")
            batch = torch.stack([clip_input(gen), clip_input(ref)]).to(device)
            embedded = F.normalize(clip_model.encode_image(batch).float(), dim=-1)
            similarity = float((embedded[0] * embedded[1]).sum().cpu())
            batch = torch.stack([lpips_input(gen), lpips_input(ref)]).to(device)
            distance = float(lpips_model(batch[:1], batch[1:], normalize=True).item())
            pairs.append(
                {
                    "video_id": video_id,
                    "frame": index,
                    "clip": similarity,
                    "lpips": distance,
                }
            )
            generated_frames.append(to_tensor(gen))
            reference_frames.append(to_tensor(ref))

        for frames, features in (
            (generated_frames, generated_features),
            (reference_frames, reference_features),
        ):
            for offset in range(0, len(frames), 8):
                batch = torch.stack(frames[offset : offset + 8]).to(device)
                features.append(fid_model(batch)[0].flatten(1).cpu().numpy())

    gen, ref = np.concatenate(generated_features), np.concatenate(reference_features)
    fid = calculate_frechet_distance(
        gen.mean(axis=0),
        np.cov(gen, rowvar=False),
        ref.mean(axis=0),
        np.cov(ref, rowvar=False),
    )
    return {
        "frames": len(pairs),
        "clip": float(np.mean([pair["clip"] for pair in pairs])),
        "lpips": float(np.mean([pair["lpips"] for pair in pairs])),
        "fid": float(fid),
        "per_frame": pairs,
    }


def main(device="cuda"):
    import torch

    with torch.no_grad():
        metrics = score(device)
    (OUTPUT / "reference_metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
