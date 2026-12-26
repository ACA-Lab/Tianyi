"""Segment requested anatomical labels in a NIfTI volume with VoxTell v1.1."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from voxtell.inference.predictor import VoxTellPredictor

REPO_ID = "mrokuss/VoxTell"
REVISION = "0809ac94c5ed594198bf4e85d63245cf222464d7"


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)

    snapshot = Path(
        snapshot_download(
            REPO_ID,
            revision=REVISION,
            allow_patterns=[
                "voxtell_v1.1/plans.json",
                "voxtell_v1.1/fold_0/checkpoint_final.pth",
                "embeddings/voxtell_v1.1/labels.json",
                "embeddings/voxtell_v1.1/text_embeddings.npz",
            ],
        )
    )
    predictor = VoxTellPredictor(
        model_dir=str(snapshot / "voxtell_v1.1"),
        device=torch.device(device),
        embedding_bank=str(snapshot / "embeddings/voxtell_v1.1/text_embeddings.npz"),
        use_precomputed_embeddings=False,
    )
    missing = set(args.labels) - predictor.embedding_bank.keys()
    if missing:
        parser.error(
            f"Labels absent from the released embedding bank: {', '.join(sorted(missing))}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictor.predict_from_files(
        str(args.input),
        str(args.output_dir),
        args.labels,
        save_combined=False,
        verbose=True,
    )


if __name__ == "__main__":
    main()
