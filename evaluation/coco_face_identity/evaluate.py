"""Generate 100 reference-conditioned images and score face identity on CPU."""

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def generate_shards(runner, output, env, *, device_key="GPU_ID"):
    rows = (output / "requests.jsonl").read_text().splitlines(keepends=True)
    devices = env.get(device_key, "0").split(",")
    shards = []
    for index, device in enumerate(devices):
        start, end = (len(rows) * i // len(devices) for i in (index, index + 1))
        shard = f"requests-{index:02d}.jsonl"
        (output / shard).write_text("".join(rows[start:end]))
        shards.append((device, shard))

    def generate(job):
        device, shard = job
        subprocess.run(
            [runner, "--requests", f"/outputs/{shard}"],
            check=True,
            env={**env, device_key: device},
        )

    with ThreadPoolExecutor(max_workers=len(shards)) as pool:
        list(pool.map(generate, shards))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=(
            "photomaker_v1",
            "photomaker_v2",
            "ip_adapter_faceid",
            "kolors_faceid_plus",
            "storymaker",
            "instantid",
        ),
        default="photomaker_v2",
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (args.output_dir or Path("outputs") / args.model).resolve()
    model = ROOT / "tianyi/models" / args.model
    face_model = json.loads((model / "config.json").read_text())["face_model"]
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    runner = model / "run.sh"
    styles = {
        "ip_adapter_faceid": "faceid",
        "kolors_faceid_plus": "kolors_faceid_plus",
        "storymaker": "storymaker",
        "instantid": "instantid",
    }
    prompt_style = styles.get(args.model, "photomaker")
    subprocess.run(
        [
            launcher,
            "a100-cu124-py310-cpu",
            "python",
            "-m",
            "evaluation.coco_face_identity._dataset",
            "--prompt-style",
            prompt_style,
        ],
        check=True,
        env=env,
    )
    score_options = []
    bootstrap_seeds = {
        "kolors_faceid_plus": "2049",
        "storymaker": "1686",
        "instantid": "899",
    }
    if args.model in bootstrap_seeds:
        generate_shards(runner, output, env)
        score_options = ["--bootstrap-seed", bootstrap_seeds[args.model]]
    else:
        subprocess.run(
            [runner, "--requests", "/outputs/requests.jsonl"], check=True, env=env
        )
    if args.model == "instantid":
        score_options.append("--native-normalization")
    subprocess.run(
        [
            launcher,
            "a100-cu124-liveportrait-score",
            "python",
            "-m",
            "evaluation.coco_face_identity._score",
            face_model,
            *score_options,
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
