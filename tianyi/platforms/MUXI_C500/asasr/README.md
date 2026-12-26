# ASASR on MetaX C500

ASASR restores portraits using its SR and DPO LoRA adapters on FLUX.1-dev. It center-crops the input and resizes it to 512 × 512. Inference uses BF16, an empty prompt, 28 steps, guidance 3.5 and the author's AdaIN color correction. Both adapter weights are 1. [ASASR weights](https://huggingface.co/wafer-bob/ASASR/tree/4e9f495d9d63dd4014bace185bdfd667e1b3d0bf)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to the allocated render node, and provide `HF_TOKEN` with access to [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev).

Example input · [portrait.jpg](../../../models/asasr/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/asasr/run.sh \
  --image /workspace/tianyi/models/asasr/portrait.jpg --output /outputs/restored.png \
  --seed 42
```

The [evaluation](../../../../evaluation/commons_football_sr/README.md) restores 42 Wikimedia Commons portrait crops from 128 × 128 bicubic inputs with seeds 42–83. The archived mean RGB PSNR was 24.3234 dB on C500 and 24.3352 dB on A100.

```sh
python3 -m evaluation.commons_football_sr.evaluate_MUXIC500
```
