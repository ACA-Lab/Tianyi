# Obama portrait DDPM on MetaX C500

This unconditional diffusion model generates 128 × 128 portraits. C500 uses
the [A100 sampler](../../../models/unconditional_ddpm.py) with FP32 weights,
150 denoising steps and one image per batch.

## Inference

Follow the [C500 setup](../README.md#setup) and set `HF_TOKEN` if you have
access to the [author's checkpoint](https://huggingface.co/nroggendorff/obama/tree/b7e02904f46ad327f4eb2448abfcc41ac34641c5).
For a local copy, set `TIANYI_ASSET_DIR` to the parent of `obama_ddpm/`.
Keep `model_index.json`, `scheduler/` and `unet/` together in that folder.

```sh
TIANYI_OUTPUT_DIR=outputs/obama_ddpm \
  bash tianyi/platforms/MUXI_C500/obama_ddpm/run.sh --seed 42 --output-dir /outputs
```

## Evaluation

Keep the same checkpoint settings. The [evaluation](../../../../evaluation/obama_portraits/README.md)
compares 53 portraits generated with seeds 42–94 against 53 crops from public
government photographs. It reports KID and FID on the CPU.

```sh
python3 -m evaluation.obama_portraits.evaluate_MUXIC500
```
