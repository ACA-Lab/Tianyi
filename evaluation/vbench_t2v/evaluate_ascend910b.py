"""Generate the 15 VBench videos on one Ascend 910B and score all 16 dimensions."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.vbench_t2v.evaluate import ROOT, summarize_variants, write_requests


def expected_frames(model_dir, config):
    for key in ("vbench_i2v_expected_frames", "vbench_decoded_frames"):
        if key in config:
            return config[key]
    sampling = config.get("sampling", {})
    for key in ("video_length", "num_frames", "frames"):
        if key in sampling:
            return sampling[key]

    sampling_file = model_dir / "sampling.json"
    if sampling_file.is_file():
        return json.loads(sampling_file.read_text())["target_video_length"]

    workflow = model_dir / "workflow.json"
    if not workflow.is_file():
        return None
    graph = json.loads(workflow.read_text())
    frame_keys = {
        "EmptyHunyuanLatentVideo": "length",
        "WanImageToVideo": "length",
        "WanVideoImageClipEncode": "num_frames",
        "WanVideoImageToVideoEncode": "num_frames",
        "WanFunInpaintToVideo": "length",
        "WanVaceToVideo": "length",
        "WanPhantomSubjectToVideo": "length",
        "LTXVImgToVideo": "length",
        "EmptyLTXVLatentVideo": "length",
    }
    for node in graph.values():
        key = frame_keys.get(node["class_type"])
        if key:
            frames = node["inputs"][key]
            if isinstance(frames, list):
                return graph[frames[0]]["inputs"]["value"]
            return frames
    return None


def evaluate(*, image_conditioned=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--expected-frames", type=int)
    args = parser.parse_args()
    model_dir = ROOT / "tianyi/models" / args.model
    config = json.loads((model_dir / "config.json").read_text())
    output = args.output_dir or ROOT / "outputs" / args.model / "vbench-ascend910b"
    if variants := config.get("vbench_variants"):
        for variant in variants:
            evaluate_variant(args, config, output / variant, variant=variant)
        summarize_variants(output, config)
    else:
        evaluate_variant(args, config, output, image_conditioned=image_conditioned)


def evaluate_variant(args, config, output, *, image_conditioned=False, variant=None):
    model = ROOT / "tianyi/platforms/Ascend_910B" / args.model
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    judge_env = {**env, "TIANYI_ASCEND_PYTHONPATH": "/opt/vbench:/opt/pixart"}
    launcher = ["bash", ROOT / "scripts/run_ascend910b.sh", "-m"]
    if image_conditioned:
        subprocess.run(
            [*launcher, "evaluation.vbench_i2v._dataset"], env=judge_env, check=True
        )
        score = "evaluation.vbench_i2v._score_ascend910b"
    else:
        write_requests(output, config)
        score = "evaluation.vbench_t2v._score_ascend910b"
    inference_args = (
        config.get("vbench_i2v_inference_args", []) if image_conditioned else []
    )
    if variant:
        inference_args = ["--variant", variant]
    subprocess.run(
        [model / "run.sh", "--requests", "/outputs/requests.jsonl", *inference_args],
        env=env,
        check=True,
    )
    options = ["--device", "cpu"]
    frames = args.expected_frames
    if frames is None:
        frames = expected_frames(ROOT / "tianyi/models" / args.model, config)
    if frames is not None:
        options.extend(["--expected-frames", str(frames)])
    if image_conditioned and config.get("vbench_i2v_disable_tf32"):
        options.append("--disable-tf32")
    if image_conditioned and "vbench_i2v_metric" in config:
        options.extend(["--metric-name", config["vbench_i2v_metric"]])
    if not image_conditioned:
        if "vbench_metric" in config:
            options.extend(["--metric-name", config["vbench_metric"]])
        if config.get("vbench_background_frame_batch") == 1:
            options.append("--framewise-background")
    subprocess.run([*launcher, score, *options], env=judge_env, check=True)


if __name__ == "__main__":
    evaluate()
