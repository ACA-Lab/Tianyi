# SeedVR2 7B still-image upscaling on Ascend 910B

The runner downloads the [FP16 DiT and VAE](https://huggingface.co/numz/SeedVR2_comfyUI) and processes images in filename order. The seed starts at 42 and increases by one per image.

```bash
tianyi/platforms/Ascend_910B/seedvr2_comfy_stills/run.sh --input /workspace/tianyi/models/seedvr2_comfy_stills/still --output-dir /outputs/restored
tianyi/platforms/Ascend_910B/seedvr2_comfy_stills/run.sh --evaluate
```

[Evaluation](../../../../evaluation/reds_seedvr100/) compares SeedVR2 and bicubic upscaling on 100 [REDS](https://huggingface.co/datasets/snah/REDS) validation images using PSNR and SSIM.
