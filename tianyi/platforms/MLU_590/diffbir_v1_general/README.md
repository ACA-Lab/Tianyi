# DiffBIR v1 General on MLU590

[DiffBIR v1 General](https://huggingface.co/lxq007/DiffBIR/tree/072829acc62ad378afa55e6005c634788c83ee6c) restores an image at 4× its original dimensions. It uses SwinIR for preprocessing, then runs 50 DDIM steps and applies wavelet color correction.

## Inference

A 128 × 128 input produces a 512 × 512 image at `outputs/restored.png`.

Example input · [portrait.jpg](../../../models/diffbir_v1_general/portrait.jpg)

```bash
tianyi/platforms/MLU_590/diffbir_v1_general/run.sh \
  --image /workspace/tianyi/models/diffbir_v1_general/portrait.jpg --seed 42 \
  --output /outputs/restored.png
```

## Evaluation

The evaluator downsamples [96 Wikimedia Commons portraits](../../../../evaluation/commons_portraits/README.md) to 128 × 128 using bicubic interpolation. It restores each portrait with seed 42 plus its zero-based index and compares the result with the 512 × 512 reference.

```bash
python3 evaluation/commons_portraits/evaluate_MLU590.py --model diffbir_v1_general
```

Mean RGB PSNR was 23.6436 dB on MLU590 and 23.6976 dB on A100.
