"""Transcribe speech with Wav2Vec2 Base 960h and greedy CTC decoding."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from tianyi.models.wav2vec2_audio import read_audio


def load(device="cuda"):
    directory = snapshot_download(
        **json.loads(Path(__file__).with_name("config.json").read_text())
    )
    model = Wav2Vec2ForCTC.from_pretrained(directory, torch_dtype=torch.float32)
    return Wav2Vec2Processor.from_pretrained(directory), model.to(device).eval()


@torch.inference_mode()
def transcribe(processor, model, path, *, ffmpeg="/usr/bin/ffmpeg"):
    audio = read_audio(path, ffmpeg=ffmpeg)
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt").input_values.to(
        model.device
    )
    logits = model(inputs).logits
    return processor.batch_decode(logits.argmax(dim=-1), group_tokens=True)[0]


def main(loader=load, predict=transcribe):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", required=True, type=Path)
    args = parser.parse_args()
    print(predict(*loader(), args.audio))


if __name__ == "__main__":
    main()
