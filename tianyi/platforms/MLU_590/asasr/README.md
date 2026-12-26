# ASASR on MLU590

ASASR restores a low-resolution image with the SR and DPO adapters for FLUX.1-dev. It uses a square center crop at 512 × 512, BF16, 28 FlowMatch Euler steps, guidance 3.5 and the author's color correction. The runner downloads the [two adapters](https://huggingface.co/wafer-bob/ASASR/tree/4e9f495d9d63dd4014bace185bdfd667e1b3d0bf) and the [FLUX.1-dev base](https://huggingface.co/black-forest-labs/FLUX.1-dev/tree/7a2a78fe44f3a51c8ab95f1b6de4de8148def560). The base requires Hugging Face access.

Example input · [portrait.jpg](../../../models/asasr/portrait.jpg)

```sh
bash tianyi/platforms/MLU_590/asasr/run.sh \
  --image /workspace/tianyi/models/asasr/portrait.jpg --seed 42 \
  --output /outputs/restored.png
```

```sh
python3 evaluation/commons_football_sr/evaluate_MLU590.py --model asasr
```

The evaluation reports full-frame RGB PSNR and SSIM for the same 42 paired portraits as A100. [Dataset and metrics](../../../../evaluation/commons_football_sr/README.md)
