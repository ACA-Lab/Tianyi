"""Score SceneDreamer landscapes against five frozen Wikimedia Commons references."""

import argparse
import hashlib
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
        if (
            path.exists()
            and hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
        ):
            continue
        request = Request(
            item["url"],
            headers={"User-Agent": "Tianyi/1.0 (https://github.com/ACA-Lab/Tianyi)"},
        )
        with urlopen(request, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"Reference image changed: {item['title']}")
        path.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="scenedreamer", choices=("scenedreamer",))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/scenedreamer/commons_kid_mlu590",
    )
    parser.add_argument("--terrain-dir", type=Path)
    parser.add_argument("--latent-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    prepare(output / "reference")
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        for seed in SEEDS:
            if args.terrain_dir is not None:
                folder = output / f"seed{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                for name in ("heightmap.npy", "semanticmap.png", "treemap.png"):
                    source = args.terrain_dir / f"seed{seed}" / name
                    target = folder / name
                    if source.resolve() != target.resolve():
                        shutil.copyfile(source, target)
            latent_args = []
            if args.latent_dir is not None:
                folder = output / f"seed{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                source = args.latent_dir / f"seed{seed}" / "latent.npy"
                target = folder / "latent.npy"
                if source.resolve() != target.resolve():
                    shutil.copyfile(source, target)
                latent_args = ["--latent", f"/outputs/seed{seed}/latent.npy"]
            subprocess.run(
                [
                    ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
                    "--seed",
                    str(seed),
                    "--output-dir",
                    f"/outputs/seed{seed}",
                    *latent_args,
                    *(["--reuse-terrain"] if args.terrain_dir is not None else []),
                ],
                check=True,
                env=env,
            )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--scenedreamer-score",
            "-m",
            "evaluation.scenedreamer_kid.score_MLU590",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
