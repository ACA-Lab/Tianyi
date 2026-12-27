"""Score MeshGPT-preview against the lamp and table GSO class references."""

import argparse
import json
from pathlib import Path
from statistics import mean

from evaluation.gso_trellis_text.protocol import FIXTURES, chamfer, references
from tianyi.models.meshgpt_preview.infer import CONFIG, generate, load_model


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/outputs/meshgpt_preview/gso2")
    )
    args = parser.parse_args()
    output = args.output_dir
    fixtures = json.loads(FIXTURES.read_text())
    references(fixtures, output / "reference")
    config = json.loads(CONFIG.read_text())
    model = load_model(config["checkpoint"], device)
    results = []
    for seed, fixture in enumerate(fixtures, start=42):
        prompt = fixture["prompt"]
        mesh = output / "meshes" / f"{prompt}.obj"
        reference = output / "reference" / fixture["mesh"]
        generate(
            model,
            prompt,
            mesh,
            seed,
            temperature=config["temperature"],
            max_seq_len=config["max_seq_len"],
        )
        results.append(
            {
                "prompt": prompt,
                "reference": fixture["mesh"],
                "seed": seed,
                "chamfer_l1": chamfer(mesh, reference, seed),
            }
        )
    metrics = {
        "metric": "GSO2 class-matched proxy Chamfer-L1",
        "value": mean(row["chamfer_l1"] for row in results),
        "per_sample": results,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
