# Volodymyr Butterfly DDPM on MLU590

This unconditional DDPM generates 64 × 64 butterfly images. The MLU590 port uses the same pinned FP32 UNet, 1,000 denoising steps and four-image batches as A100. [Checkpoint](https://huggingface.co/Volodymyr/diffusion-on-pokemon-subset/tree/cf041fa7ee6fc53c95ef7445819eac1086aea4dc)

## Inference

Run from the repository root with the shared MLU590 image. The launcher downloads the weights and scheduler from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/volodymyr_butterfly_ddpm/run.sh \
  --seed 42 --count 4 --output-dir /outputs/butterflies
```

## Evaluation

The evaluator generates 100 images and compares them with 100 fixed iNaturalist photographs. It extracts ImageNet Inception-v3 pool features on MLU590 and reports KID and FID. The archived MLU590 result was **KID 0.18139532** and **FID 268.36784**. [Reference protocol](../../../../evaluation/inat_butterfly/README.md)

```sh
python3 evaluation/inat_butterfly/evaluate_MLU590.py --model volodymyr_butterfly_ddpm
```
