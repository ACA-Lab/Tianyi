"""Generate the frozen videos and score the model's recorded VBench protocol."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def write_requests(dest, options, *, prompts=None, initial_noise_dir=None):
    dest.mkdir(parents=True, exist_ok=True)
    sample_count = options.get("vbench_sample_count", 15)
    fixture_file = (
        "fixtures.json" if sample_count == 15 else f"fixtures{sample_count}.json"
    )
    fixtures = json.loads(Path(__file__).with_name(fixture_file).read_text())
    layout_file = options.get("vbench_layout_file")
    layouts = (
        json.loads(Path(__file__).with_name(layout_file).read_text())
        if layout_file
        else None
    )
    with (dest / "requests.jsonl").open("w") as file:
        for row in fixtures:
            req = {
                "prompt": row["prompt"]
                if prompts is None
                else prompts[row["fixture_id"]],
                "seed": row["seed"],
                "output": f"/outputs/videos/{row['fixture_id']}.mp4",
            }
            if layouts is not None:
                req["layout"] = layouts[row["fixture_id"]]
            if initial_noise_dir is not None:
                req["initial_noise"] = f"{initial_noise_dir}/{row['seed']}.pt"
            file.write(json.dumps(req) + "\n")


def evaluate_variant(
    model, dest, options, *, variant=None, generate_only=False, score_only=False
):
    sample_count = options.get("vbench_sample_count", 15)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(dest)}
    if not score_only:
        write_requests(dest, options)
        subprocess.run(
            [
                ROOT / "tianyi/models" / model / "run.sh",
                *(("--variant", variant) if variant else ()),
                "--requests",
                "/outputs/requests.jsonl",
            ],
            env=env,
            check=True,
        )
    if generate_only:
        return
    score_module = {
        "custom_input": "_custom_score",
        "stratified_plus_all_clips": "_assigned_score",
    }.get(options.get("vbench_mode"), "_score")
    cpu = options.get("vbench_device") == "cpu"
    cmd = [
        ROOT / "scripts/run_a100.sh",
        "a100-cu117-vbench-cpu" if cpu else "a100-cu117-vbench",
        "python",
        "-m",
        f"evaluation.vbench_t2v.{score_module}",
    ]
    if cpu:
        cmd.extend(["--device", "cpu"])
    if sample_count != 15:
        cmd.extend(
            [
                "--fixtures",
                f"/workspace/evaluation/vbench_t2v/fixtures{sample_count}.json",
            ]
        )
    if dimensions := options.get("vbench_assigned_dimensions"):
        cmd.extend(["--assigned-dimensions", *dimensions])
    if metric := options.get("vbench_metric"):
        cmd.extend(["--metric-name", metric])
    if frames := options.get("vbench_decoded_frames"):
        cmd.extend(["--expected-frames", str(frames)])
    if options.get("vbench_match_color_boxes"):
        cmd.append("--match-color-boxes")
    if options.get("vbench_omit_undefined_color"):
        cmd.append("--omit-undefined-color")
    if options.get("vbench_clip_on_cuda"):
        cmd.append("--clip-on-cuda")
    if options.get("vbench_background_frame_batch") == 1:
        cmd.append("--framewise-background")
    subprocess.run(
        cmd, env={**env, "GPU_ID": env.get("GPU_ID", "0").split(",")[0]}, check=True
    )


def summarize_variants(dest, options):
    scores = {}
    for variant in options["vbench_variants"]:
        metrics = json.loads((dest / variant / "vbench_metrics.json").read_text())
        scores[variant] = metrics["vbench_macro_mean_16"]
    result = {"variant_macro_means": scores}
    if options.get("vbench_merge_variants", True):
        result["mean_of_variant_macros"] = sum(scores.values()) / len(scores)
    (dest / "vbench_metrics.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Directory under tianyi/models")
    parser.add_argument(
        "--output-dir", type=Path, help="Parent directory for the evaluation"
    )
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--generate-only", action="store_true")
    phase.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    stage = {"generate_only": args.generate_only, "score_only": args.score_only}
    options = json.loads(
        (ROOT / "tianyi/models" / args.model / "config.json").read_text()
    )
    protocol = (
        "vbench-custom-pose15"
        if options.get("vbench_mode") == "custom_input"
        else f"vbench-t2v{options.get('vbench_sample_count', 15)}"
    )
    dest = ((args.output_dir or Path("outputs") / args.model) / protocol).resolve()
    variants = options.get("vbench_variants")
    if not variants:
        evaluate_variant(args.model, dest, options, **stage)
        return

    for variant in variants:
        evaluate_variant(args.model, dest / variant, options, variant=variant, **stage)
    if not args.generate_only:
        summarize_variants(dest, options)


if __name__ == "__main__":
    main()
