"""Score SceneDreamer landscapes against five frozen Wikimedia Commons references."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
REFERENCES = Path(__file__).with_name("references.json")
SEEDS = range(42, 47)


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for item in json.loads(REFERENCES.read_text()):
        path = directory / item["file"]
        if path.is_file():
            continue
        request = Request(
            item["url"],
            headers={"User-Agent": "Tianyi/1.0 (https://github.com/ACA-Lab/Tianyi)"},
        )
        with urlopen(request, timeout=60) as response:
            path.write_bytes(response.read())


def render_args(output, seed, terrain_dir, latent_dir=None):
    folder = output / f"seed{seed}"
    args = ["--seed", str(seed), "--output-dir", f"/outputs/{folder.name}"]
    if terrain_dir:
        copy_inputs(
            terrain_dir / folder.name,
            folder,
            ("heightmap.npy", "semanticmap.png", "treemap.png"),
        )
        args.append("--reuse-terrain")
    if latent_dir:
        copy_inputs(latent_dir / folder.name, folder, ("latent.npy",))
        args.extend(["--latent", f"/outputs/{folder.name}/latent.npy"])
    return args


def copy_inputs(source, target, names):
    if source.resolve() == target.resolve():
        return
    target.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copyfile(source / name, target / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/scenedreamer/commons_kid"
    )
    parser.add_argument("--terrain-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    prepare(output / "reference")
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        for seed in SEEDS:
            subprocess.run(
                [
                    ROOT / "tianyi/models/scenedreamer/run.sh",
                    *render_args(output, seed, args.terrain_dir),
                ],
                check=True,
                env=env,
            )
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-py310",
            "python",
            "-m",
            "evaluation.scenedreamer_kid.score",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
