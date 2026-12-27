"""Generate ImageNet-class images with the publisher's PixNerd prediction entry point."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from huggingface_hub import hf_hub_download

SOURCE = Path("/opt/tianyi/pixnerd")


def prepare():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--label", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.count <= 100:
        parser.error("--count must be between 1 and 100")
    if args.label is not None and not 0 <= args.label < 1000:
        parser.error("--label must be between 0 and 999")
    config_path = Path(__file__).with_name("config.json")
    config = json.loads(config_path.read_text())
    checkpoint = hf_hub_download(**config["checkpoint"])
    labels = [10 * i if args.label is None else args.label for i in range(args.count)]
    rows = [{"seed": args.seed + i, "label": label} for i, label in enumerate(labels)]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    prediction = yaml.safe_load(config_path.with_name("predict.yaml").read_text())
    return checkpoint, rows, args.output_dir, prediction


def main():
    checkpoint, rows, output_dir, prediction = prepare()
    with TemporaryDirectory() as temporary:
        run = Path(temporary)
        manifest = run / "samples.json"
        manifest.write_text(json.dumps(rows))
        prediction["trainer"]["default_root_dir"] = str(run)
        prediction["trainer"]["callbacks"][0]["init_args"]["save_dir"] = str(
            run / "images"
        )
        prediction["data"]["pred_dataset"]["init_args"] = {
            "manifest_path": str(manifest)
        }
        settings = run / "predict.yaml"
        settings.write_text(yaml.safe_dump(prediction, sort_keys=False))
        subprocess.run(
            [
                sys.executable,
                SOURCE / "main.py",
                "predict",
                "--config",
                settings,
                "--ckpt_path",
                checkpoint,
            ],
            cwd=SOURCE,
            check=True,
        )
        for position, row in enumerate(rows):
            name = (
                f"sample_{position:03d}_seed{row['seed']}_label{row['label']:04d}.png"
            )
            shutil.move(run / "images" / "predict" / name, output_dir / name)


if __name__ == "__main__":
    main()
