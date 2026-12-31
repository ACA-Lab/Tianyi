"""Compute Clean-FID polynomial KID on the matched-frequency ImageNetV2 split."""

import argparse
import json
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from huggingface_hub import hf_hub_download


def extract_reference(destination):
    archive = hf_hub_download(
        "vaishaal/ImageNetV2",
        "imagenetv2-matched-frequency.tar.gz",
        repo_type="dataset",
        revision="d626240be2538720e83103a0e1178d24aca8b12c",
    )
    with tarfile.open(archive) as tar:
        for entry in tar:
            path = PurePosixPath(entry.name)
            if (
                entry.isfile()
                and path.suffix == ".jpeg"
                and path.parent.name.isdecimal()
            ):
                target = destination / path.parent.name / path.name
                target.parent.mkdir(exist_ok=True)
                with tar.extractfile(entry) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)


def main(device="cuda", *, sharded=True, reference_features=None):
    import numpy as np
    import torch
    from cleanfid import fid

    from evaluation.clean_fid.metrics import prepare_inception

    root = Path("/outputs")
    generated = root / "generated"
    expected = {f"{shard}/{i:03d}.png" for shard in range(4) for i in range(25)}
    if not sharded:
        expected = {f"{i:03d}.png" for i in range(100)}
    if {str(p.relative_to(generated)) for p in generated.rglob("*.png")} != expected:
        raise ValueError("Expected the 100 numbered AiM images")
    prepare_inception()
    device = torch.device(device)
    model = fid.build_feature_extractor("clean", device, use_dataparallel=False)
    options = dict(
        model=model, num_workers=0, batch_size=32, device=device, mode="clean"
    )
    if reference_features is None:
        with tempfile.TemporaryDirectory() as folder:
            extract_reference(Path(folder))
            reference = fid.get_folder_features(folder, **options)
    else:
        reference = np.load(reference_features, allow_pickle=False)
        if reference.shape != (10000, 2048) or reference.dtype != np.float32:
            raise ValueError("Expected 10,000 float32 ImageNetV2 feature vectors")
    if len(reference) != 10000:
        raise ValueError(
            f"Expected 10,000 ImageNetV2 reference images, got {len(reference)}"
        )
    samples = fid.get_folder_features(str(generated), **options)
    np.save(root / "reference_inception_features.npy", reference)
    np.save(root / "generated_inception_features.npy", samples)
    np.random.seed(0)
    # The archived AiM run draws generated rows before reference rows.
    kid = fid.kernel_distance(reference, samples, num_subsets=100, max_subset_size=1000)
    result = {"kid": float(kid), "generated": len(samples), "reference": len(reference)}
    (root / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--flat", action="store_true", help="Read one directory of 100 images"
    )
    parser.add_argument("--reference-features", type=Path)
    args = parser.parse_args()
    main(
        "cpu" if args.cpu else "cuda",
        sharded=not args.flat,
        reference_features=args.reference_features,
    )
