"""Extract acoustic features with Chinese Wav2Vec2 Base."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForPreTraining

from tianyi.models.wav2vec2_audio import read_audio


def load():
    directory = snapshot_download(
        **json.loads(Path(__file__).with_name("config.json").read_text())
    )
    model = Wav2Vec2ForPreTraining.from_pretrained(directory, torch_dtype=torch.float32)
    return Wav2Vec2FeatureExtractor.from_pretrained(directory), model.to("cuda").eval()


def features(extractor, path):
    return extractor(
        read_audio(path), sampling_rate=16000, return_tensors="pt"
    ).input_values.to("cuda")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    extractor, model = load()
    output = model(features(extractor, args.audio))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output.projected_states.cpu(), args.output)


if __name__ == "__main__":
    main()
