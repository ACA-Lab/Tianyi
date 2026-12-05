"""Score the archived Sonic evaluation protocol on generated HDTF videos."""

import argparse
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from evaluation.sonic_hdtf.prepare import FIXTURES


def syncnet(videos, cases):
    from huggingface_hub import hf_hub_download
    from SyncNetInstance_calc_scores import SyncNetInstance

    scorer = SyncNetInstance()
    scorer.loadParameters(
        hf_hub_download(
            "lithiumice/syncnet",
            "syncnet_v2.model",
            revision="16abbb51f33a0f34acd9add2ad0741bce6496531",
        )
    )
    scores = []
    with TemporaryDirectory(prefix="sonic-syncnet-") as directory:
        work = Path(directory)
        for case in cases:
            sample = case["id"]
            video = work / f"{sample}.mp4"
            video.symlink_to(videos / video.name)
            options = SimpleNamespace(
                tmp_dir=directory, reference=sample, vshift=15, batch_size=20
            )
            offset, confidence, distance = scorer.evaluate(
                options, videofile=str(video)
            )
            scores.append(
                dict(
                    id=sample,
                    sync_c=float(confidence),
                    sync_d=float(distance),
                    offset=int(offset),
                )
            )
    return {
        "count": len(scores),
        "sync_c_macro_mean": fmean(row["sync_c"] for row in scores),
        "sync_d_macro_mean": fmean(row["sync_d"] for row in scores),
        "absolute_offset_frames_macro_mean": fmean(
            abs(row["offset"]) for row in scores
        ),
        "results": scores,
    }


def smoothness(output, videos, cases):
    import torch
    from vbench import VBench

    results = output / "vbench"
    results.mkdir(exist_ok=True)
    annotations = results / "empty_full_info.json"
    annotations.write_text("[]\n")
    with TemporaryDirectory(prefix="sonic-vbench-") as directory:
        work = Path(directory)
        for case in cases:
            video = videos / f"{case['id']}.mp4"
            (work / video.name).symlink_to(video)
        VBench(torch.device("cuda"), str(annotations), str(results)).evaluate(
            videos_path=str(work),
            name="sonic",
            prompt_list=[],
            dimension_list=["motion_smoothness"],
            local=True,
            read_frame=False,
            mode="custom_input",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metric", choices=["syncnet", "smoothness"])
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    output = args.output_dir.resolve()
    videos = output / "videos"
    cases = json.loads(FIXTURES.read_text())
    if args.metric == "syncnet":
        result = syncnet(videos, cases)
        (output / "syncnet.json").write_text(json.dumps(result, indent=2) + "\n")
    else:
        smoothness(output, videos, cases)


if __name__ == "__main__":
    main()
