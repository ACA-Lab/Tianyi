"""Generate ImageNet images with ARPG-XXL and the LlamaGen VQ-16 decoder."""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

MODEL_ID = "hp-l33/ARPG"
REVISION = "16d0288afb4154053741243c053950554ace4663"


def load_models():
    source = snapshot_download(
        MODEL_ID,
        revision=REVISION,
        allow_patterns=["arpg.py", "vq_model.py", "arpg_1b.pt"],
    )
    vq_checkpoint = hf_hub_download(
        "FoundationVision/LlamaGen",
        "vq_ds16_c2i.pt",
        revision="81e41139272c038412e4fe8f1c52a51ebbf95b8b",
    )
    sys.path.insert(0, source)
    from arpg import ARPG_models, precompute_freqs_cis_2d
    from vq_model import VQ_models

    with torch.device("meta"):
        model = ARPG_models["ARPG-XXL"](num_classes=1000, vocab_size=16384)
        decoder = VQ_models["VQ-16"]()
    weights = torch.load(
        Path(source) / "arpg_1b.pt", map_location="cpu", mmap=True, weights_only=True
    )["state_dict"]
    model.load_state_dict(weights, assign=True)
    config = model.config
    model.freqs_cis = precompute_freqs_cis_2d(
        int(model.image_seq_len**0.5),
        config.dim // config.n_head,
        config.rope_base,
        config.cls_token_num,
    )
    decoder.load_state_dict(
        torch.load(vq_checkpoint, map_location="cpu", mmap=True, weights_only=True)[
            "model"
        ],
        assign=True,
    )
    return model.eval().cuda(), decoder.eval().cuda()


@torch.inference_mode()
def generate(model, decoder, class_id, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    condition = torch.tensor([class_id], device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        tokens = model.generate(
            condition=condition,
            num_iter=64,
            guidance_scale=4,
            cfg_schedule="constant",
            sample_schedule="arccos",
            temperature=1.0,
            top_k=600,
        )
        image = decoder.decode_code(tokens, shape=(1, 8, 16, 16))
    pixels = (127.5 * image[0] + 128.0).clamp(0, 255).to("cpu", torch.uint8)
    return Image.fromarray(pixels.permute(1, 2, 0).numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--class-id", type=int, choices=range(1000), metavar="0..999")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.start < 0 or args.count < 1 or args.stride < 1:
        parser.error(
            "--start must be nonnegative and --count and --stride must be positive"
        )
    stop = args.start + args.count * args.stride
    positions = range(args.start, stop, args.stride)
    if args.class_id is None and positions[-1] >= 10000:
        parser.error("Positions above 9999 require --class-id")

    torch.set_num_threads(4)
    model, decoder = load_models()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for position in positions:
        class_id = position // 10 if args.class_id is None else args.class_id
        image = generate(model, decoder, class_id, 42 + position)
        image.save(args.output_dir / f"{position:05d}.png")


if __name__ == "__main__":
    main()
