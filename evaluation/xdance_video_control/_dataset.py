"""Recreate the 15 X-Dance driving clips and corresponding first-frame references."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from huggingface_hub import hf_hub_download

FFMPEG = "/opt/tianyi/xdance/bin/ffmpeg"
FILTER = "fps=16,scale=480:832:force_original_aspect_ratio=decrease,pad=480:832:(ow-iw)/2:(oh-ih)/2:color=black"


def prepare(output, *, ffmpeg=FFMPEG):
    fixture = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    dataset = dict(
        repo_id=fixture["repo_id"], repo_type="dataset", revision=fixture["revision"]
    )
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    requests = []
    for i, sample in enumerate(fixture["samples"]):
        folder = sample["source"]
        source = hf_hub_download(**dataset, filename=f"{folder}/video.mp4")
        prompt = (
            Path(hf_hub_download(**dataset, filename=f"{folder}/prompt.txt"))
            .read_text()
            .strip()
        )
        control = inputs / f"control_{i:02d}.mp4"
        ref = inputs / f"reference_{i:02d}.png"
        cmd = [ffmpeg, "-v", "error", "-y"]
        subprocess.run(
            [
                *cmd,
                "-ss",
                str(sample["offset"]),
                "-i",
                source,
                "-vf",
                FILTER,
                "-frames:v",
                "33",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                str(control),
            ],
            check=True,
        )
        subprocess.run(
            [*cmd, "-i", str(control), "-frames:v", "1", str(ref)], check=True
        )
        if (
            hashlib.sha256(control.read_bytes()).hexdigest() != sample["control_sha256"]
            or hashlib.sha256(ref.read_bytes()).hexdigest()
            != sample["reference_sha256"]
        ):
            raise ValueError(
                f"X-Dance inputs for sample {i} differ from the scored fixtures"
            )
        requests.append(
            dict(
                image=str(ref),
                control=str(control),
                prompt=prompt,
                seed=sample["seed"],
                output=str(output / "videos" / f"video_{i:02d}.mp4"),
            )
        )
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in requests)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default=FFMPEG)
    prepare(Path("/outputs"), ffmpeg=parser.parse_args().ffmpeg)
