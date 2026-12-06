"""Score the pretraining loss over the fixed AISHELL-1 test speakers and masks."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers.models.wav2vec2.modeling_wav2vec2 import (
    _compute_mask_indices,
    _sample_negative_indices,
)


def sample_masks(length, config):
    mask = _compute_mask_indices(
        (1, length),
        mask_prob=config.mask_time_prob,
        mask_length=config.mask_time_length,
        min_masks=config.mask_time_min_masks,
    )
    negatives = _sample_negative_indices(
        (1, length), num_negatives=config.num_negatives, mask_time_indices=mask
    )
    return mask, negatives


def summarize(rows):
    frames = sum(row["masked_frame_count"] for row in rows)
    return {
        "utterances": len(rows),
        "masked_frame_count": frames,
        "mean_total_pretraining_loss_per_masked_frame": sum(
            row["total_pretraining_loss_sum"] for row in rows
        )
        / frames,
        "mean_contrastive_loss_per_masked_frame": sum(
            row["contrastive_loss_sum"] for row in rows
        )
        / frames,
        "mean_diversity_loss_per_masked_frame": sum(
            row["diversity_loss_sum"] for row in rows
        )
        / frames,
        "mean_codevector_perplexity_weighted_by_masked_frames": sum(
            row["codevector_perplexity"] * row["masked_frame_count"] for row in rows
        )
        / frames,
    }


@torch.inference_mode()
def main(model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    recordings = Path(__file__).with_name("recordings.txt").read_text().splitlines()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    if model_package == "tianyi.models":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    np.random.seed(42)
    inference = import_module(f"{model_package}.{args.model}.infer")
    extractor, model = inference.load()
    rows = []
    for recording in recordings:
        wav = hf_hub_download(
            "shenyunhang/AISHELL-1",
            recording,
            repo_type="dataset",
            revision="2724409d538167445e43ebf846990319f12a1cbf",
        )
        inputs = inference.features(extractor, wav)
        length = int(model._get_feat_extract_output_lengths(inputs.shape[-1]))
        mask, negatives = sample_masks(length, model.config)
        result = model(
            input_values=inputs,
            mask_time_indices=torch.as_tensor(mask, device=inputs.device),
            sampled_negative_indices=torch.as_tensor(
                negatives, dtype=torch.long, device=inputs.device
            ),
        )
        rows.append(
            {
                "path": recording,
                "feature_sequence_length": length,
                "masked_frame_count": int(mask.sum()),
                "total_pretraining_loss_sum": result.loss.item(),
                "contrastive_loss_sum": result.contrastive_loss.item(),
                "diversity_loss_sum": result.diversity_loss.item(),
                "codevector_perplexity": result.codevector_perplexity.item(),
            }
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "per_utterance.jsonl").open("w") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")
    metrics = summarize(rows)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
