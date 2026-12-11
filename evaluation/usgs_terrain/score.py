"""Score 100 generated and 100 reference heightmaps with Clean-FID features."""

import argparse
import json
from pathlib import Path

import torch
from cleanfid.features import build_feature_extractor
from cleanfid.fid import fid_from_feats, get_files_features

from evaluation.clean_fid.metrics import kid_subset_scores, prepare_inception
from evaluation.usgs_terrain.references import prepare_references


def metrics(reference, generated):
    values = kid_subset_scores(
        reference, generated, subset_size=50, num_subsets=100, seed=20261109
    )
    return {
        "kid": float(values.mean()),
        "kid_std": float(values.std(ddof=1)),
        "kid_subset_scores": values.tolist(),
        "fid": float(fid_from_feats(reference, generated)),
        "reference_count": len(reference),
        "generated_count": len(generated),
    }


def score(output, device="cuda"):
    if str(device).split(":", 1)[0] == "mlu":
        from tianyi.platforms.MLU_590.precision import set_precision

        set_precision()
    device = torch.device(device)
    prepare_references(output / "references")
    names = range(100)
    reference = [output / "references" / f"reference_{i:03d}.png" for i in names]
    generated = [
        output / "generated" / f"generated_{i:03d}_seed{42 + i}.png" for i in names
    ]

    prepare_inception()
    model = build_feature_extractor("clean", device, use_dataparallel=False)
    kwargs = dict(
        model=model, batch_size=16, num_workers=2, device=device, mode="clean"
    )
    ref = get_files_features(list(map(str, reference)), **kwargs)
    gen = get_files_features(list(map(str, generated)), **kwargs)
    result = metrics(ref, gen)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["kid"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    score(Path("/outputs"), parser.parse_args().device)
