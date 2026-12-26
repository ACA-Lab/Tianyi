"""Compute commaVQ teacher-forced next-frame token logits for 20 front-camera frames."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from commavq.gpt import GPT, GPTConfig
from commavq.vqvae import CompressorConfig, Encoder
from huggingface_hub import snapshot_download


def checkpoint():
    return Path(
        snapshot_download(
            **json.loads(Path(__file__).with_name("config.json").read_text())
        )
    )


def load_gpt(directory, *, device="cuda"):
    config = GPTConfig()
    with torch.device("meta"):
        model = GPT(config)
    weights = torch.load(
        directory / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    matrices = (
        "attn.c_attn.weight",
        "attn.c_proj.weight",
        "mlp.c_fc.weight",
        "mlp.c_proj.weight",
    )
    state = {
        name: value.T.contiguous() if name.endswith(matrices) else value
        for name, value in weights.items()
        if not name.endswith((".attn.masked_bias", ".attn.bias"))
    }
    mask = torch.ones((config.block_size, config.block_size), dtype=torch.bool).tril()
    state["causal_mask"] = mask[None, None]
    model.load_state_dict(state, assign=True)
    return model.eval().to(device, dtype=torch.bfloat16)


def crop_frame(path):
    rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    if (height, width) == (128, 256):
        return rgb
    scale = 567 / 455
    crop_w, crop_h = int(512 * scale), int(256 * scale)
    x = width // 2 - crop_w // 2 - int(47.6 * scale) // 2
    y = height // 2 - crop_h // 2
    if x < 0 or y < 0 or x + crop_w > width or y + crop_h > height:
        raise ValueError(f"{path} is too small for the commaVQ front-camera crop")
    return cv2.resize(
        rgb[y : y + crop_h, x : x + crop_w], (256, 128), interpolation=cv2.INTER_LINEAR
    )


@torch.inference_mode()
def encode_frames(directory, paths, *, device="cuda"):
    with torch.device("meta"):
        encoder = Encoder(CompressorConfig())
    state = torch.load(
        directory / "encoder_pytorch_model.bin", map_location="cpu", weights_only=True
    )
    encoder.load_state_dict(state, assign=True)
    encoder.eval().to(device)
    frames = []
    for offset in range(0, len(paths), 8):
        pixels = np.stack([crop_frame(path) for path in paths[offset : offset + 8]])
        batch = (
            torch.from_numpy(pixels).permute(0, 3, 1, 2).to(device, dtype=torch.float32)
        )
        frames.append(encoder(batch).cpu().numpy().astype(np.int16))
    return np.concatenate(frames)


@torch.inference_mode()
def target_logits(model, codes):
    bos = np.full((len(codes), 1), model.config.bos_token, dtype=np.int64)
    sequence = torch.from_numpy(np.concatenate((bos, codes), axis=1).reshape(-1)).to(
        next(model.parameters()).device
    )
    context = (len(codes) - 1) * model.config.tokens_per_frame
    logits = model(sequence[:-1].unsqueeze(0))[0, context - 1 :].float()
    return logits, sequence[context:]


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", nargs=20, type=Path, required=True, metavar="JPEG")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    directory = checkpoint()
    codes = encode_frames(directory, args.frames, device=device)
    logits, targets = target_logits(load_gpt(directory, device=device), codes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, logits=logits.cpu().numpy(), targets=targets.cpu().numpy())


if __name__ == "__main__":
    main()
