"""Score ReStyle outputs with VBench and paired DINO and CLIP similarities."""

import json
import os
import random
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import clip
import cv2
import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from torch.nn.functional import normalize

from evaluation.ltx23_restyle.fixtures import prompt_for, read_fixtures
from evaluation.vbench_i2v._judge_assets import REPO, REVISION, link
from evaluation.vbench_i2v._score import decode_all_frames

DIMENSIONS = ("subject_consistency", "background_consistency", "motion_smoothness")
DINO = "dino_model/dino_vitbase16_pretrain.pth"
CLIP = "clip_model/ViT-B-32.pt"
FILES = (DINO, CLIP, "amt_model/amt-s.pth")


def sampled_frames(path):
    video = cv2.VideoCapture(str(path))
    frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = sorted({round(index * (frame_count - 1) / 15) for index in range(16)})
    frames = []
    try:
        for index in indices:
            video.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, pixels = video.read()
            if not ok:
                raise ValueError(f"Cannot read frame {index} from {path}")
            frames.append(Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)))
    finally:
        video.release()
    return frames, indices


def cosine(first, second):
    return float(
        (normalize(first.float(), dim=-1) * normalize(second.float(), dim=-1))
        .sum(-1)
        .mean()
    )


@torch.inference_mode()
def paired_scores(
    work, count, device, dino, clip_model, dino_transform, clip_transform
):
    def batch(images, transform):
        return torch.stack([transform(image) for image in images]).to(device)

    results = []
    for index in range(count):
        source, source_indices = sampled_frames(work / "sources" / f"{index:03d}.mp4")
        generated, output_indices = sampled_frames(work / "videos" / f"{index:03d}.mp4")
        with Image.open(work / "references" / f"{index:03d}.jpg") as style:
            reference = clip_model.encode_image(
                batch([style.convert("RGB")], clip_transform)
            )
        clip_generated = clip_model.encode_image(batch(generated, clip_transform))
        results.append(
            {
                "position": index,
                "source_frame_indices": source_indices,
                "output_frame_indices": output_indices,
                "dino_source_content_cosine_mean": cosine(
                    dino(batch(generated, dino_transform)),
                    dino(batch(source, dino_transform)),
                ),
                "clip_source_content_cosine_mean": cosine(
                    clip_generated,
                    clip_model.encode_image(batch(source, clip_transform)),
                ),
                "clip_style_reference_cosine_mean": cosine(clip_generated, reference),
            }
        )
    return results


def main(device="cuda:0"):
    work = Path("/outputs")
    videos = work / "videos"
    fixtures = read_fixtures()
    prompts = {}
    for index, fixture in enumerate(fixtures):
        path = videos / f"{index:03d}.mp4"
        if decode_all_frames(path) != 97:
            raise ValueError(f"Expected 97 decoded frames in {path.name}")
        prompts[path.name] = prompt_for(fixture)

    cache = work / "judge_cache"
    snapshot = Path(snapshot_download(REPO, revision=REVISION, allow_patterns=FILES))
    for name in FILES:
        link(snapshot / name, cache / name)
    link(Path("/opt/dino"), cache / "dino_model/facebookresearch_dino_main")
    os.environ["VBENCH_CACHE_DIR"] = str(cache)

    import vbench
    from vbench.utils import dino_transform_Image

    torch.set_num_threads(4)
    random.seed(20261118)
    np.random.seed(20261118)
    torch.manual_seed(20261118)
    device = torch.device(device)
    dino = torch.hub.load("/opt/dino", "dino_vitb16", source="local", pretrained=False)
    dino.load_state_dict(
        torch.load(snapshot / DINO, map_location="cpu", weights_only=True)
    )
    dino = dino.to(device).eval()

    info = Path(vbench.__file__).with_name("VBench_full_info.json")
    results_dir = work / "vbench"
    judge = vbench.VBench(device, str(info), str(results_dir))
    # VBench forwards local checkpoint metadata to torch.hub. Supply the loaded DINO.
    hub_load = torch.hub.load

    def load_model(*args, **kwargs):
        if kwargs.get("model") == "dino_vitb16" and kwargs.get("source") == "local":
            return dino
        return hub_load(*args, **kwargs)

    with patch.object(torch.hub, "load", load_model):
        judge.evaluate(
            str(videos),
            name="restyle",
            prompt_list=prompts,
            dimension_list=list(DIMENSIONS),
            local=True,
            read_frame=False,
            mode="custom_input",
            imaging_quality_preprocessing_mode="longer",
        )
    vbench_scores = json.loads((results_dir / "restyle_eval_results.json").read_text())
    for dimension in DIMENSIONS:
        names = [Path(row["video_path"]).name for row in vbench_scores[dimension][1]]
        if sorted(names) != sorted(prompts):
            raise ValueError(f"Incomplete VBench coverage for {dimension}")
    clip_model, clip_transform = clip.load(
        str(snapshot / CLIP), device=device, jit=False
    )
    paired = paired_scores(
        work,
        len(fixtures),
        device,
        dino,
        clip_model.eval(),
        dino_transform_Image(224),
        clip_transform,
    )
    summary = {
        "sample_count": len(fixtures),
        "vbench": {dimension: vbench_scores[dimension][0] for dimension in DIMENSIONS},
        "paired": {
            key: mean(row[key] for row in paired)
            for key in (
                "dino_source_content_cosine_mean",
                "clip_source_content_cosine_mean",
                "clip_style_reference_cosine_mean",
            )
        },
    }
    (work / "paired_scores.json").write_text(
        json.dumps(paired, indent=2, allow_nan=False) + "\n"
    )
    (work / "metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    main("cpu" if os.environ.get("TIANYI_VBENCH_CPU") == "1" else "cuda:0")
