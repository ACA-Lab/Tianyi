# LCM SDXL on MLU590

LCM SDXL edits a photo using the distilled [LCM UNet](https://huggingface.co/latent-consistency/lcm-sdxl/tree/8b5d1b76b33abc5a5887c3f9ee8bffea2365dfe1) in place of the original denoiser in [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b). The first run downloads both FP16 checkpoints from Hugging Face.

## Inference

Save the photo as `outputs/source.jpg` and run from the repository root.

```bash
bash tianyi/platforms/MLU_590/lcm_sdxl/run.sh \
    --image /outputs/source.jpg --prompt 'Turn the photo into a clay sculpture' \
    --seed 42 --output /outputs/edited.png
```

The runner resizes the full image to 1024 × 1024 with Lanczos. It requests 4 LCM steps with guidance 1.5 and strength 0.5.

## ImgEdit

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model lcm_sdxl
```

[ImgEdit](../../../../evaluation/imgedit/README.md) uses the same 50 image and instruction pairs and seeds 42–91 as the [A100 run](../../../models/lcm_sdxl/README.md). The Judge writes its normalized score to `outputs/lcm_sdxl/imgedit50-mlu590/metrics.json`.
