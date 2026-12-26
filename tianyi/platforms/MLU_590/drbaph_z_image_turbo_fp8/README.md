# drbaph Z-Image-Turbo FP8 on MLU590

This is the E4M3 checkpoint of Z-Image-Turbo. The MLU590 launcher converts the denoiser weights to BF16 on CPU once and verifies the converted checkpoint before caching it. Inference runs on MLU590 with the official Turbo text encoder and VAE. The archived setup uses 512 × 512 images, 50 steps, and CFG 7.5 with zero negative conditioning. [FP8 checkpoint](https://huggingface.co/drbaph/Z-Image-Turbo-FP8/tree/935d8c79249cdf6053daa13c37bf8246e0f7d8f6) · [Turbo components](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6)

## Inference

The shared image downloads the pinned files on first use. Set `HF_HOME` to place the weights and converted checkpoint on your data disk.

```sh
bash tianyi/platforms/MLU_590/drbaph_z_image_turbo_fp8/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/drbaph_z_image_turbo_fp8/bench.png
```

## Evaluation

GenEval generates images for the first 100 prompts on MLU590 and scores them on CPU. The archived run scored **0.775**.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model drbaph_z_image_turbo_fp8
```
