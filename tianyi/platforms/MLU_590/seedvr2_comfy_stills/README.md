# SeedVR2 7B still-image upscaling on MLU590

SeedVR2 7B restores detail in low-resolution images. This entry uses the standalone upscaler with FP16 DiT and VAE weights, SDPA, and CPU offload between generation phases. [Author code](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler/tree/4490bd1f482e026674543386bb2a4d176da245b9) · [Weights](https://huggingface.co/numz/SeedVR2_comfyUI/tree/09ced71023636e9bc8cdf9cdecfb2625d1e691e8)

## Inference

The first run downloads both checkpoints. The runner targets a short side of 720 pixels, caps the long side at 1280, and writes PNG files to the output directory.

Example input · [still](../../../models/seedvr2_comfy_stills/still/)

```sh
bash tianyi/platforms/MLU_590/seedvr2_comfy_stills/run.sh \
  --input /workspace/tianyi/models/seedvr2_comfy_stills/still --seed 42 \
  --output-dir /outputs/seedvr2
```

## Evaluation

The evaluator downloads 100 image pairs from REDS validation and restores each low-resolution frame independently, using seeds 42–141. It reports RGB PSNR and SSIM averaged across ten sequences, with bicubic interpolation as a baseline. The archived MLU590 run scored **25.4581 dB** PSNR and **0.73096** SSIM. [REDS protocol](../../../../evaluation/reds_seedvr100/README.md)

```sh
python3 evaluation/reds_seedvr100/evaluate_MLU590.py --model seedvr2_comfy_stills
```

Restored images, per-frame scores and `metrics.json` go to `outputs/seedvr2_comfy_stills/reds100-mlu590/`.
