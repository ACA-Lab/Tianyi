"""Score one 15-caption retrieval pool with the author's 272D TMR evaluator."""

import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from mld.models.architectures.temos.motionencoder.actor import ActorAgnosticEncoder
from mld.models.architectures.temos.textencoder.distillbert_actor import (
    DistilbertActorAgnosticEncoder,
)

from tianyi.platforms.MLU_590.motionstreamer.weights import load_weights


def motion_batch(paths):
    motions = [np.load(path) for path in paths]
    batch = np.zeros((len(motions), 300, 272), dtype=np.float32)
    lengths = []
    for i, (path, motion) in enumerate(zip(paths, motions, strict=True)):
        if motion.ndim != 2 or motion.shape[1] != 272 or not 0 < len(motion) <= 300:
            raise ValueError(f"Invalid TMR motion shape for {path}: {motion.shape}")
        if not np.isfinite(motion).all():
            raise ValueError(f"Nonfinite TMR motion values in {path}")
        batch[i, : len(motion)] = motion
        lengths.append(len(motion))
    return torch.from_numpy(batch), torch.tensor(lengths)


def distance_matrix(text, motion):
    squares = -2 * (text @ motion.T)
    squares += np.square(text).sum(axis=1, keepdims=True)
    squares += np.square(motion).sum(axis=1)
    return np.sqrt(np.maximum(squares, 0))


def retrieval_scores(distances):
    matches = np.argsort(distances, axis=1) == np.arange(len(distances))[:, None]
    return {
        **{
            f"R_precision_at_{k}": float(matches[:, :k].any(axis=1).mean())
            for k in (1, 2, 3)
        },
        "matching_score_euclidean": float(distances.trace() / len(distances)),
    }


def load_evaluator():
    distilbert = snapshot_download(
        "distilbert/distilbert-base-uncased",
        revision="12040accade4e8a0f71eabdb258fecc2e7e948be",
        allow_patterns=["*.json", "vocab.txt", "model.safetensors"],
    )
    text = DistilbertActorAgnosticEncoder(
        distilbert, num_layers=4, latent_dim=256, vae=True
    )
    motion = ActorAgnosticEncoder(
        nfeats=272, num_layers=4, latent_dim=256, vae=True, max_len=300
    )
    state = load_weights("Evaluator_272/epoch=99.ckpt", "state_dict")
    for module, prefix in ((text, "textencoder."), (motion, "motionencoder.")):
        module.load_state_dict(
            {
                k.removeprefix(prefix): v
                for k, v in state.items()
                if k.startswith(prefix)
            }
        )
    return text.eval(), motion.eval()


@torch.inference_mode()
def main():
    output = Path("/outputs")
    cases = [
        json.loads(line)
        for line in (output / "requests.jsonl").read_text().splitlines()
    ]
    if len(cases) != 15:
        raise ValueError(f"Expected 15 retrieval cases, found {len(cases)}")
    text, motion = load_evaluator()
    captions = text([row["caption"] for row in cases]).loc.numpy()
    predicted = motion(*motion_batch([row["output"] for row in cases])).loc.numpy()
    reference = motion(*motion_batch([row["reference"] for row in cases])).loc.numpy()
    predicted_distances = distance_matrix(captions, predicted)
    rng = np.random.default_rng(20261124)
    shuffled = [
        retrieval_scores(predicted_distances[:, rng.permutation(len(cases))])
        for _ in range(1000)
    ]
    result = {
        "sample_count": len(cases),
        **retrieval_scores(predicted_distances),
        "ground_truth": retrieval_scores(distance_matrix(captions, reference)),
        "random_permutation": {
            f"R_precision_at_{k}_mean": float(
                np.mean([row[f"R_precision_at_{k}"] for row in shuffled])
            )
            for k in (1, 3)
        },
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
