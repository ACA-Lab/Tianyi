"""Score paired DIV2K crops with pixel PSNR and clean-mode Inception features."""

import argparse
import json
import math
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluation.clean_fid.metrics import prepare_inception, score_folders
from evaluation.clean_fid.paired import score_paired_files
from evaluation.div2k_sr.score import archive


def main(model_package="tianyi.models", *, use_dataparallel=True):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    infer = import_module(f"{model_package}.{args.model}.infer")
    model = infer.load_model()
    references = args.output_dir / "reference"
    generated = args.output_dir / "reconstructions"
    references.mkdir(exist_ok=True)
    generated.mkdir(exist_ok=True)
    config_path = Path(__file__).resolve().parents[2]
    config_path = config_path / "tianyi/models" / args.model / "config.json"
    config = json.loads(config_path.read_text())
    scores = []
    with (
        archive("DIV2K_valid_HR.zip") as source,
        (args.output_dir / "per_sample.jsonl").open("w") as stream,
    ):
        for number in range(801, 901):
            name = f"{number:04d}.png"
            with (
                source.open(f"DIV2K_valid_HR/{name}") as member,
                Image.open(member) as image,
            ):
                left, top = (image.width - 512) // 2, (image.height - 512) // 2
                target = image.convert("RGB").crop((left, top, left + 512, top + 512))
            output = infer.reconstruct(model, target)
            target.save(references / name)
            output.save(generated / name)
            delta = np.asarray(output, dtype=np.float64) - np.asarray(
                target, dtype=np.float64
            )
            mse = float(np.mean(delta**2))
            psnr = 10 * math.log10(255**2 / mse) if mse else math.inf
            scores.append(psnr)
            stream.write(
                json.dumps({"image": name, "mse_rgb": mse, "psnr_db": psnr}) + "\n"
            )
    del model
    metrics = {"count": len(scores), "mean_psnr_db": sum(scores) / len(scores)}
    if config.get("distribution_metric") == "paired_kid":
        paths = [
            [str(folder / f"{n:04d}.png") for n in range(801, 901)]
            for folder in (references, generated)
        ]
        metrics["paired_kid"] = score_paired_files(
            paths, args.output_dir / "kid_features.npz"
        )
    else:
        torch.set_num_threads(4)
        prepare_inception()
        fid, kid = score_folders(
            generated,
            references,
            batch_size=16,
            kid_seed=0,
            use_dataparallel=use_dataparallel,
        )
        metrics.update(fid=fid, kid=kid)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
