"""Score each generated WAV against its VGGSound class label with CLAP."""

import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
import soundfile as sf
import soxr
import torch
from transformers import ClapModel, ClapProcessor

from tianyi.platforms.MLU_590.precision import set_precision

OUTPUT = Path("/outputs")
MODEL = "laion/clap-htsat-unfused"
REVISION = "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"


def read_audio(name):
    stereo, rate = sf.read(
        OUTPUT / "audio" / f"{name}.wav", dtype="float32", always_2d=True
    )
    mono = stereo.mean(axis=1, dtype=np.float32)
    return soxr.resample(mono, rate, 48000, quality="HQ").astype(np.float32, copy=False)


@torch.inference_mode()
def main():
    samples = []
    for batch in range(4):
        with (OUTPUT / f"batch-{batch}.csv").open(newline="") as stream:
            samples.extend(csv.DictReader(stream))
    if len(samples) != 100 or len({item["id"] for item in samples}) != 100:
        raise ValueError("Expected 100 distinct VGGSound test clips")

    set_precision()
    processor = ClapProcessor.from_pretrained(MODEL, revision=REVISION)
    model = ClapModel.from_pretrained(MODEL, revision=REVISION).eval().to("mlu:0")
    scores = {}
    for start in range(0, len(samples), 4):
        items = samples[start : start + 4]
        batch = processor(
            text=[row["caption"] for row in items],
            audios=[read_audio(row["id"]) for row in items],
            sampling_rate=48000,
            padding=True,
            return_tensors="pt",
        ).to("mlu:0")
        text = model.get_text_features(
            input_ids=batch["input_ids"], attention_mask=batch.get("attention_mask")
        )
        audio = model.get_audio_features(
            input_features=batch["input_features"], is_longer=batch.get("is_longer")
        )
        values = (text * audio).sum(dim=-1).cpu().tolist()
        for row, value in zip(items, values, strict=True):
            scores[row["id"]] = value

    metrics = {"clap_category_cosine": mean(scores.values()), "clips": scores}
    (OUTPUT / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    print(f"CLAP category cosine: {metrics['clap_category_cosine']:.6f}")


if __name__ == "__main__":
    main()
