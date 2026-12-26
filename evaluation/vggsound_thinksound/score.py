import argparse
import json
from pathlib import Path

import numpy as np
import soundfile
import soxr
import torch
from transformers import ClapModel, ClapProcessor

REPO_ID = "laion/clap-htsat-unfused"
REVISION = "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"
SAMPLE_RATE = 48000


def load_audio(path):
    audio, sample_rate = soundfile.read(path, dtype="float32", always_2d=True)
    if audio.size == 0:
        raise ValueError(f"Empty audio file {path}")
    return soxr.resample(
        audio.mean(axis=1, dtype=np.float32), sample_rate, SAMPLE_RATE, quality="HQ"
    )


@torch.inference_mode()
def score(samples, directory, device="cuda:0"):
    processor = ClapProcessor.from_pretrained(REPO_ID, revision=REVISION)
    model = ClapModel.from_pretrained(REPO_ID, revision=REVISION).eval().to(device)
    scores = []
    for start in range(0, len(samples), 4):
        batch = samples[start : start + 4]
        inputs = processor(
            text=[sample["label"] for sample in batch],
            audios=[load_audio(directory / f"{sample['id']}.wav") for sample in batch],
            sampling_rate=SAMPLE_RATE,
            padding=True,
            return_tensors="pt",
        ).to(device)
        text = model.get_text_features(
            input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask")
        )
        audio = model.get_audio_features(
            input_features=inputs["input_features"], is_longer=inputs.get("is_longer")
        )
        for sample, similarity in zip(batch, (text * audio).sum(dim=-1).tolist()):
            scores.append(
                {
                    "id": sample["id"],
                    "caption": sample["label"],
                    "clap_cosine": similarity,
                }
            )
    return scores


def main():
    parser = argparse.ArgumentParser(
        description="Score the frozen VGGSound subset with LAION CLAP."
    )
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    samples = json.loads(
        Path(__file__).with_name("fixtures.json").read_text(encoding="utf-8")
    )["samples"]
    scores = score(samples, args.audio_dir, args.device)
    mean = float(np.mean([row["clap_cosine"] for row in scores]))
    result = {
        "metric": "mean_clap_cosine",
        "count": len(scores),
        "mean": mean,
        "scores": scores,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"CLAP cosine ({len(scores)} clips): {mean:.10f}")


if __name__ == "__main__":
    main()
