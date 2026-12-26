# SD Aurora 128 on MLU590

[SD Aurora 128](https://huggingface.co/alkiskoudounas/sd-aurora-128px) is an unconditional DDPM trained on aurora photographs. Each seed produces a 128 × 128 image without a text prompt.

## Inference

Run from the repository root in the shared MLU590 environment. The first run downloads the [pinned checkpoint](../../../models/sd_aurora_128/config.json) from Hugging Face. The MLU runs 1,000 denoising steps in FP32. NumPy computes the initial noise and the 999 variance samples in A100 Philox order.

```sh
bash tianyi/platforms/MLU_590/sd_aurora_128/run.sh --seed 42 --output-dir /outputs/sd_aurora_128
```

## Evaluation

```sh
python3 evaluation/clean_fid/evaluate_MLU590.py --model sd_aurora_128
```

The [Clean-FID evaluator](../../../../evaluation/clean_fid/README.md) generates 100 images with seeds 42–141. It downloads [110 Wikimedia Commons photos](../../../../evaluation/clean_fid/aurora_photos.csv), center-crops them to 128 × 128 and computes FID on the CPU.
