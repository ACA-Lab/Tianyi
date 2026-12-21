"""Score the six cubemap projections of each panorama with VBench."""

import json
import os
from pathlib import Path

from evaluation.odvista360.inputs import video_ids
from evaluation.vbench_i2v._judge_assets import REPO, REVISION, link

DIMENSIONS = ("aesthetic_quality", "imaging_quality", "overall_consistency")
FILES = (
    "clip_model/ViT-L-14.pt",
    "aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth",
    "pyiqa_model/musiq_spaq_ckpt-358bb6af.pth",
    "ViCLIP/ViClip-InternVid-10M-FLT.pth",
    "ViCLIP/bpe_simple_vocab_16e6.txt.gz",
)
OUTPUT = Path("/outputs")


def main(device="cuda"):
    import torch
    from huggingface_hub import snapshot_download

    from evaluation.vbench_i2v._score import decode_all_frames

    folder = OUTPUT / "vbench"
    inputs = folder / "faces"
    inputs.mkdir(parents=True, exist_ok=True)
    mapping = {}
    for index, video_id in enumerate(video_ids()):
        sample = OUTPUT / "generated/generated_videos" / f"sample_{index:03d}"
        info = json.loads((sample / "generation_info.json").read_text())
        if info["video_id"] != video_id:
            raise ValueError(f"Unexpected generated video for {video_id}")
        for face in "FRBLUD":
            original = sample / "cube_faces" / f"face_{face}.mp4"
            if decode_all_frames(original) != 27:
                raise ValueError(f"Expected 27 decoded frames in {original}")
            name = f"sample_{index:03d}_{video_id}_face_{face}.mp4"
            link(original, inputs / name)
            mapping[name] = info["caption"]

    cache = folder / "cache"
    snapshot = Path(snapshot_download(REPO, revision=REVISION, allow_patterns=FILES))
    for name in FILES:
        link(snapshot / name, cache / name)
    os.environ["VBENCH_CACHE_DIR"] = str(cache)

    import vbench
    from vbench import VBench

    info = Path(vbench.__file__).with_name("VBench_full_info.json")
    scorer = VBench(torch.device(device), str(info), str(folder))
    scorer.evaluate(
        str(inputs),
        name="odvista360",
        prompt_list=mapping,
        dimension_list=list(DIMENSIONS),
        local=True,
        mode="custom_input",
        imaging_quality_preprocessing_mode="longer",
    )
    results = json.loads((folder / "odvista360_eval_results.json").read_text())
    metrics = {}
    for dimension in DIMENSIONS:
        mean, rows = results[dimension]
        if len(rows) != len(mapping):
            raise ValueError(f"Incomplete VBench coverage for {dimension}")
        metrics[dimension] = {"mean": float(mean), "per_face": rows}
    (OUTPUT / "vbench_metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
