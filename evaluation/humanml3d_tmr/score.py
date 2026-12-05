"""Score unnormalized embeddings from the official MotionStreamer TMR encoders."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from mld.models.architectures.temos.motionencoder.actor import ActorAgnosticEncoder
from mld.models.architectures.temos.textencoder.distillbert_actor import (
    DistilbertActorAgnosticEncoder,
)
from utils.eval_trans import calculate_R_precision, euclidean_distance_matrix

from evaluation.humanml3d_tmr.data import prepare

ROOT = Path("/outputs")
CONFIG = (
    Path(__file__).resolve().parents[2] / "tianyi/models/motionstreamer/config.json"
)


def load_encoders():
    config = json.loads(CONFIG.read_text())
    checkpoint = hf_hub_download(
        **config["checkpoint"], filename="Evaluator_272/epoch=99.ckpt"
    )
    distilbert = snapshot_download(
        repo_id="distilbert/distilbert-base-uncased",
        revision="12040accade4e8a0f71eabdb258fecc2e7e948be",
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "tokenizer*.json",
            "vocab.txt",
        ],
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    text = DistilbertActorAgnosticEncoder(
        distilbert, num_layers=4, latent_dim=256, vae=True
    )
    motion = ActorAgnosticEncoder(
        nfeats=272, vae=True, num_layers=4, latent_dim=256, max_len=300
    )
    for prefix, encoder in (("textencoder.", text), ("motionencoder.", motion)):
        encoder.load_state_dict(
            {
                key[len(prefix) :]: value
                for key, value in state.items()
                if key.startswith(prefix)
            }
        )
    return text.eval(), motion.eval()


def motion_embeddings(encoder, motions):
    batch = np.zeros((len(motions), 300, 272), dtype=np.float32)
    lengths = []
    for index, motion in enumerate(motions):
        frames = len(motion)
        if (
            frames == 0
            or frames > 300
            or motion.shape != (frames, 272)
            or not np.isfinite(motion).all()
        ):
            raise ValueError(f"Invalid TMR motion at position {index}: {motion.shape}")
        batch[index, :frames] = motion
        lengths.append(frames)
    return encoder(torch.from_numpy(batch), torch.tensor(lengths)).loc.numpy()


def retrieval(text, motion):
    top, matching = calculate_R_precision(text, motion, top_k=3, sum_all=True)
    return {
        **{
            f"R_precision_at_{index}": float(value / len(text))
            for index, value in enumerate(top, 1)
        },
        "matching_score_euclidean": float(matching / len(text)),
    }


@torch.inference_mode()
def score(root):
    requests = json.loads((root / "requests.json").read_text())
    ids = [item["id"] for item in requests]
    reference = [np.load(root / "reference" / f"{item}.npy") for item in ids]
    generated = []
    for item in ids:
        with np.load(root / "generated" / f"{item}.npz") as arrays:
            generated.append(arrays["motion"])
    text_encoder, motion_encoder = load_encoders()
    text = text_encoder([item["prompt"] for item in requests]).loc.numpy()
    gt = motion_embeddings(motion_encoder, reference)
    pred = motion_embeddings(motion_encoder, generated)
    if not all(np.isfinite(embedding).all() for embedding in (text, gt, pred)):
        raise ValueError("Nonfinite TMR embedding")
    gt_dist = euclidean_distance_matrix(text, gt)
    pred_dist = euclidean_distance_matrix(text, pred)
    rng = np.random.default_rng(20261124)
    shuffled = [retrieval(text, pred[rng.permutation(len(pred))]) for _ in range(1000)]
    result = {
        "n": len(ids),
        "generated_motion": retrieval(text, pred),
        "gt_caption_aligned_baseline": retrieval(text, gt),
        "random_permutation_R1_mean": float(
            np.mean([row["R_precision_at_1"] for row in shuffled])
        ),
        "correct_motion_ranks": (
            np.argsort(pred_dist, axis=1) == np.arange(len(ids))[:, None]
        )
        .argmax(axis=1)
        .tolist(),
    }
    np.savez_compressed(
        root / "retrieval_distances.npz",
        ids=ids,
        text_vs_generated=pred_dist,
        text_vs_ground_truth=gt_dist,
    )
    (root / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    if parser.parse_args().prepare:
        prepare(ROOT)
    else:
        score(ROOT)
