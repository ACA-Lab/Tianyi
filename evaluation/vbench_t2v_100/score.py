"""Score the final XL videos with the archived seven VBench dimensions."""

import json
import math
import os
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from evaluation.vbench_i2v._judge_assets import REPO, REVISION, VBENCH_FILES, link
from evaluation.vbench_i2v._score import decode_all_frames

DIMENSIONS = (
    "subject_consistency",
    "background_consistency",
    "motion_smoothness",
    "dynamic_degree",
    "aesthetic_quality",
    "imaging_quality",
    "overall_consistency",
)
FILES = (
    *VBENCH_FILES,
    "ViCLIP/ViClip-InternVid-10M-FLT.pth",
    "ViCLIP/bpe_simple_vocab_16e6.txt.gz",
)


def prepare_judges(cache):
    source = Path(snapshot_download(REPO, revision=REVISION, allow_patterns=FILES))
    for name in FILES:
        link(source / name, cache / name)
    link(Path("/opt/dino"), cache / "dino_model/facebookresearch_dino_main")
    link(
        source / "dino_model/dino_vitbase16_pretrain.pth",
        cache / "checkpoints/dino_vitbase16_pretrain.pth",
    )
    os.environ["VBENCH_CACHE_DIR"] = str(cache)
    torch.hub.set_dir(str(cache))


def merge_scores(results, sample_ids):
    records = {index: {} for index in sample_ids}
    for result in results:
        for dimension, (_, rows) in result.items():
            for row in rows:
                index = int(Path(row["video_path"]).stem)
                value = float(row["video_results"])
                if dimension in records[index] or not math.isfinite(value):
                    raise ValueError(f"Invalid {dimension} score for video {index:04d}")
                records[index][dimension] = value
    if any(set(row) != set(DIMENSIONS) for row in records.values()):
        raise ValueError("Missing VBench scores")
    means = {
        name: sum(row[name] for row in records.values()) / len(records)
        for name in DIMENSIONS
    }
    return {
        "sample_count": len(records),
        "dimensions": means,
        "per_video": [
            {"sample_id": index, **scores} for index, scores in records.items()
        ],
    }


def main(device="cuda:0"):
    output = Path("/outputs")
    work = output / "vbench"
    prepare_judges(work / "judge_cache")
    import vbench
    from vbench import VBench

    prompts = json.loads(Path(__file__).with_name("prompts.json").read_text())
    info = Path(vbench.__file__).with_name("VBench_full_info.json")
    judge = VBench(torch.device(device), str(info), str(work))
    results = []
    for shard in range(2):
        videos = output / "videos" / f"shard{shard}"
        mapping = {
            f"{i:04d}.mp4": prompts[i] for i in range(shard * 50, (shard + 1) * 50)
        }
        for name in mapping:
            if decode_all_frames(videos / name) != 24:
                raise ValueError(f"Expected 24 decoded frames in {name}")
        name = f"shard{shard}"
        judge.evaluate(
            str(videos),
            name=name,
            prompt_list=mapping,
            dimension_list=DIMENSIONS,
            local=True,
            read_frame=False,
            mode="custom_input",
        )
        results.append(json.loads((work / f"{name}_eval_results.json").read_text()))
    metrics = merge_scores(results, range(len(prompts)))
    (output / "vbench_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics["dimensions"]))


if __name__ == "__main__":
    main()
