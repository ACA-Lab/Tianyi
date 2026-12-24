"""Score the 49-frame Wan2.1 Fun Control validation clip."""

import argparse
import json
from pathlib import Path

from evaluation.vbench_t2v._custom_score import DIMENSIONS
from evaluation.vbench_t2v.score_clip import score_clip
from tianyi.models.comfy_video import encode_ffv1

METRIC = "wanfun_control_q4km_author_validation_vbench_9d_macro_proxy_n1_49f_excl_human_action"
WORKFLOW = (
    Path(__file__).resolve().parents[2]
    / "tianyi/models/wan21_fun_control_14b_q4_k_m/workflow.json"
)


def main(*, device="cuda:0"):
    workflow = json.loads(WORKFLOW.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Generated WebP")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", default=workflow["5"]["inputs"]["text"])
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    # VBench dispatches by suffix. Decord reads the lossless Matroska container.
    video = output.parent / "wanfun_control_lossless.mp4"
    encode_ffv1([args.video.resolve()], video, fps=16, ffmpeg=args.ffmpeg)
    metrics = score_clip(
        video,
        args.prompt,
        output.parent / "vbench",
        expected_frames=workflow["7"]["inputs"]["length"],
        device=device,
        dimensions=[name for name in DIMENSIONS if name != "human_action"],
    )
    metrics[METRIC] = metrics.pop("macro_mean_9")
    output.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
