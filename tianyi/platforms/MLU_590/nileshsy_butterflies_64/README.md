# DDPM Butterflies 64 on MLU590

This unconditional model generates 64 × 64 butterfly images. The MLU590 sampler uses the published FP32 U-Net and DDPM scheduler for 1,000 steps, with one seeded MLU generator per image.

## Inference

The launcher downloads the [checkpoint from Hugging Face](https://huggingface.co/nileshsy/sd-class-butterflies-64_new/tree/f7d0a4bb2c00005a850670240920911707422ebb) and writes four numbered PNGs under `outputs/butterflies/`.

```sh
bash tianyi/platforms/MLU_590/nileshsy_butterflies_64/run.sh \
  --seed 42 --count 4 --output-dir /outputs/butterflies
```

## Evaluation

The evaluator compares 100 generated images against 70 Imageomics test PNGs using CPU Clean-FID. The archived MLU590 FID was **204.039648**. FID and KID are saved in `outputs/nileshsy_butterflies_64/butterfly-mlu590/metrics.json`.

```sh
python3 evaluation/butterfly/evaluate_MLU590.py --model nileshsy_butterflies_64
```
