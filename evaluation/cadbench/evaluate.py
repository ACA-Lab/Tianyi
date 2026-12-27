"""Generate and execute scripts for the ten frozen CADBench cases."""

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from urllib.request import urlopen
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
DATASET = (
    "https://huggingface.co/datasets/FreedomIntelligence/CADBench/resolve/"
    "62ab9da214eb305d41229a69c91df75b9d4f543e/CADBench.jsonl"
)
DATASET_SHA256 = "1660ff5d8b9131c14d589cc0bb2be856ce7a105719dd89d14af90853e223a02c"


def load_cases():
    with urlopen(DATASET, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != DATASET_SHA256:
        raise ValueError("CADBench data differs from the archived input")
    cases = [json.loads(line) for line in data.splitlines() if line.strip()]
    return [row for row in cases if row["type"] == "Simulative"][:5] + [
        row for row in cases if row["type"] == "Wild"
    ][:5]


def extract_script(text):
    fenced = re.search(r"```(?:python)?\s*([\s\S]*?)(?:```|$)", text, re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    bpy_import = re.search(r"(?m)^\s*(?:import bpy\b|from bpy\b)", text)
    return (text[bpy_import.start() :] if bpy_import else text).strip()


def execute_script(script, image, *, reviewed=None):
    options = []
    if reviewed is not None:
        digest = hashlib.sha256(script.read_bytes()).hexdigest()
        if digest not in reviewed:
            raise ValueError(f"Review {script} before execution (SHA256 {digest})")
        options = [
            "--pull=never",
            "--user",
            "65534:65534",
            "-e",
            "HOME=/tmp",
            "--workdir=/tmp",
        ]
    name = f"tianyi-cadbench-{uuid4().hex}"
    command = [
        "docker",
        "run",
        *options,
        "--rm",
        "--name",
        name,
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--pids-limit",
        "512",
        "--memory",
        "4g",
        "--cpus",
        "2",
        "--tmpfs",
        "/tmp:size=256m",
        "-e",
        "OMP_NUM_THREADS=1",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
        "--mount",
        f"type=bind,src={script},dst=/input/script.py,readonly",
        "--entrypoint",
        "/opt/blender-4.0.2/blender",
        image,
        "--background",
        "--threads",
        "1",
        "--python-exit-code",
        "1",
        "--python",
        "/input/script.py",
    ]
    try:
        result = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=45
        )
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=15)
        return False, b"timeout after 45 seconds\n"
    if result.returncode in (125, 126, 127):
        raise subprocess.CalledProcessError(result.returncode, command, result.stdout)
    return result.returncode == 0, result.stdout


def score_case(directory, index, case, image, *, reviewed=None):
    raw = (directory / f"{index:02}.txt").read_text()
    code = extract_script(raw)
    script = directory / f"{index:02}.py"
    script.write_text(code + "\n")
    result = {"id": case["id"], "type": case["type"], "seed": 42 + index}
    try:
        if not code:
            raise SyntaxError("empty script")
        ast.parse(code)
    except SyntaxError as error:
        return {
            **result,
            "syntax_valid": False,
            "execution_success": False,
            "error": str(error),
        }

    success, log = execute_script(script, image, reviewed=reviewed)
    script.with_suffix(".blender.log").write_bytes(log)
    return {**result, "syntax_valid": True, "execution_success": success}


def main(
    launcher=ROOT / "tianyi/models/blenderllm/run.sh",
    image="tianyi:a100-cu124",
    build_command=None,
    reviewed=None,
):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/blenderllm/cadbench"
    )
    args = parser.parse_args()
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    cases = load_cases()
    (directory / "requests.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "prompt": case["instruction"],
                    "seed": 42 + index,
                    "output": f"/outputs/{index:02}.txt",
                }
            )
            + "\n"
            for index, case in enumerate(cases)
        )
    )
    if build_command:
        subprocess.run(build_command, check=True)
    subprocess.run(
        [
            launcher,
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(directory)},
        check=True,
    )
    details = [
        score_case(directory, index, case, image, reviewed=reviewed)
        for index, case in enumerate(cases)
    ]
    executed = sum(row["execution_success"] for row in details)
    metrics = {
        "sample_count": len(cases),
        "syntactically_valid": sum(row["syntax_valid"] for row in details),
        "blender_executed": executed,
        "cadbench_execution_success_rate": executed / len(cases),
    }
    (directory / "score_details.json").write_text(json.dumps(details, indent=2) + "\n")
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main(
        build_command=[
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-meshcoder",
            "--build-only",
        ]
    )
