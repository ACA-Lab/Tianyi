# ASASR

ASASR combines its SR and DPO LoRA adapters with FLUX.1-dev. Both adapter weights are 1. The input is center-cropped to a square and resized to 512 × 512. Inference uses BF16, an empty prompt, 28 diffusion steps, guidance 3.5 and the author’s AdaIN color correction. [ASASR](https://github.com/wafer-bob/ASASR/tree/c7a3c19790fd8136cd4a2bd0eb32a3e41d830deb) · [Adapter weights](https://huggingface.co/wafer-bob/ASASR/tree/4e9f495d9d63dd4014bace185bdfd667e1b3d0bf) · [FLUX.1-dev access](https://huggingface.co/black-forest-labs/FLUX.1-dev)

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/asasr/run.sh --image /workspace/tianyi/models/asasr/portrait.jpg --output /outputs/restored.png --seed 42
python3 evaluation/commons_football_sr/evaluate.py --model asasr
```

The recorded run used two independent single-A100 shards. On 42 paired football portraits, ASASR scored **24.335220 dB** mean full-frame RGB PSNR and **0.729772** mean RGB SSIM. [Evaluation](../../../evaluation/commons_football_sr/README.md)
