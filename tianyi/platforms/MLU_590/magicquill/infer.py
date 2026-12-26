"""Run MagicQuill on MLU590 with E4M3 weights and a BF16 VAE."""

import json
from pathlib import Path

import torch

from tianyi.models.magicquill import infer
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    requests = infer.read_requests()
    set_precision()
    from comfy.cli_args import args

    args.gpu_only = True
    args.force_fp16 = True
    args.use_pytorch_cross_attention = True
    args.disable_xformers = True
    args.fp16_unet = True
    args.bf16_vae = True

    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    config["weights"]["allow_patterns"].extend(
        [
            "preprocessor/sk_model.pth",
            "preprocessor/sk_model2.pth",
            "inpaint/brushnet/random_mask_brushnet_ckpt/config.json",
        ]
    )
    model = infer.load_model(config)
    with torch.inference_mode():
        for request in requests:
            infer.generate(model, config, request)


if __name__ == "__main__":
    main()
