"""Generate and score the 15 VBench I2V fixtures on MLU590."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN_MLU = ROOT / "scripts/run_mlu590.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    model = ROOT / "tianyi/platforms/MLU_590" / args.model
    runner = model / "run.sh"
    if not runner.is_file():
        parser.error(f"Model {args.model!r} has no MLU590 inference entry")

    config = model / "config.json"
    if not config.is_file():
        config = ROOT / "tianyi/models" / args.model / "config.json"
    settings = json.loads(config.read_text()) if config.is_file() else {}
    frames = settings.get("vbench_i2v_expected_frames") or settings.get(
        "vbench_decoded_frames", settings.get("sampling", {}).get("num_frames", 81)
    )

    output = (args.output_dir or Path("outputs") / args.model) / "vbench-i2v15-mlu590"
    fixture_args = []
    if count := settings.get("vbench_i2v_count"):
        output = output.with_name(f"vbench-i2v{count}-mlu590")
        output.mkdir(parents=True, exist_ok=True)
        spec = json.loads(Path(__file__).with_name("fixtures.json").read_text())
        spec["fixtures"] = spec["fixtures"][:count]
        spec["sample_count"] = count
        (output / "fixtures.json").write_text(json.dumps(spec, indent=2) + "\n")
        fixture_args = ["--fixtures", "/outputs/fixtures.json"]

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    if memory := settings.get("vbench_i2v_amt_memory_mib"):
        env["TIANYI_VBENCH_AMT_MEMORY_MIB"] = str(memory)
    if settings.get("vbench_i2v_mixed_clip"):
        env["TIANYI_VBENCH_MIXED_CLIP"] = "1"
    runtime = "--vbench"
    inference_args = []
    if args.model == "lingbot_world_v2_causal_fast":
        runtime = "--vbench-i2v-native-warp"
        frames = settings["frames"]
        inference_args = settings["vbench_i2v_inference_args"]
    elif args.model in ("livetalk", "joyvasa"):
        inference_args = settings["vbench_i2v_inference_args"]
    elif args.model == "stable_animator":
        frames = 16
        inference_args = settings["vbench_i2v_inference_args"]
    elif args.model in ("cosmos_predict2_14b_i2v", "cosmos_predict2_2b_i2v"):
        runtime = "--vbench-cpu"
    elif args.model == "storymem":
        frames = settings["sampling"]["frame_num"]
        runtime = "--vbench-cpu"
    elif args.model == "dreamx_world_5b":
        frames = settings["sampling"]["frames"]
        runtime = "--vbench-cpu"
    elif args.model == "cosmos_7b_video2world_fp8":
        frames = 49
    elif args.model == "fancyvideo_i2v":
        frames = 1 + 4 * (settings["sampling"]["video_length"] - 1)
    elif args.model == "ltx23_runexx_workflows":
        frames = 25
    elif args.model == "wan22_i2v_arcshot":
        runtime = "--vbench-i2v-gather-5d"
    elif args.model == "vbvr_wan22":
        runtime = "--vbench-i2v-gather"
        frames = 97
    elif args.model == "matrix_game_3":
        runtime = "--vbench-i2v-disable-custom-tf32"
        frames = 57
    elif args.model in (
        "ati",
        "bindweave",
        "hy_omniweaving",
        "svi_wan22",
        "turbowan22_a14b_i2v",
        "video_as_prompt_wan21_14b",
        "wan22_fun_a14b_control",
        "wan22_fun_a14b_inp",
    ):
        runtime = "--vbench-i2v-clip"
    elif settings.get("vbench_i2v_cpu"):
        inference_args = settings.get("vbench_i2v_inference_args", [])
        runtime = (
            "--vbench-cpu-legacy-resize"
            if settings.get("vbench_i2v_legacy_resize")
            else "--vbench-cpu"
        )
    elif settings.get("vbench_i2v_split_time"):
        runtime = "--vbench-i2v-split-time"
    elif settings.get("vbench_i2v_gather_5d"):
        runtime = "--vbench-i2v-gather-5d"
        if settings.get("vbench_i2v_clamp_4d"):
            env["TIANYI_VBENCH_CLAMP_4D"] = "1"
    elif settings.get("vbench_i2v_gather"):
        runtime = "--vbench-i2v-gather"
    elif settings.get("vbench_i2v_cpu_border"):
        runtime = "--vbench-i2v-cpu-border"
        if settings.get("vbench_i2v_legacy_resize"):
            env["TIANYI_VBENCH_LEGACY_RESIZE"] = "1"
    elif settings.get("vbench_i2v_legacy_resize"):
        runtime = "--vbench-i2v-legacy-resize"
    elif settings.get("vbench_i2v_disable_custom_tf32"):
        runtime = "--vbench-i2v-disable-custom-tf32"
    judge = [RUN_MLU, runtime, "-m"]
    subprocess.run(
        [*judge, "evaluation.vbench_i2v._dataset", *fixture_args], env=env, check=True
    )
    subprocess.run(
        [runner, "--requests", "/outputs/requests.jsonl", *inference_args],
        env=env,
        check=True,
    )
    score = [
        *judge,
        "evaluation.vbench_i2v._score_MLU590",
        "--expected-frames",
        str(frames),
        *fixture_args,
    ]
    if settings.get("vbench_i2v_exclude_camera_motion"):
        score.append("--exclude-camera-motion")
    if refusal := settings.get("vbench_i2v_guardrail_refusal"):
        score.extend(("--guardrail-refusal", refusal))
    if metric := settings.get("vbench_i2v_metric"):
        score.extend(("--metric-name", metric))
    subprocess.run(score, env=env, check=True)


if __name__ == "__main__":
    main()
