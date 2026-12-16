# Butterfly DDPM on MLU590

[Butterfly DDPM](https://huggingface.co/tenperformer/butterfly_gen_model_diffusion) generates 128 × 128 butterfly images from noise. The model takes a seed and needs no text prompt.

## Inference

Run from the repository root with the shared MLU590 image and [A100 sine table](../chronoedit_14b/README.md#inference). The first run downloads the [pinned checkpoint](../../../models/tenperformer_butterfly_diffusion/config.json) from Hugging Face. Each image uses a separate random stream. The MLU runs all 1,000 denoising steps in FP32.

```sh
bash tianyi/platforms/MLU_590/tenperformer_butterfly_diffusion/run.sh --seed 42 --count 4 --output-dir /outputs/butterfly
```

## Evaluation

```sh
python3 evaluation/butterfly/evaluate_MLU590.py --model tenperformer_butterfly_diffusion
```

The [butterfly benchmark](../../../../evaluation/butterfly/README.md) generates 100 images in batches of four with seeds 42–141. Clean-FID compares them with the 70 test images at their original resolution. The CPU scorer uses batches of 32.
