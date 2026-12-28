# SeedVR2 Video Upscaler 7B on Ascend 910B

The upscaler downloads the [FP16 DiT and VAE](https://huggingface.co/numz/SeedVR2_comfyUI) and writes one PNG per frame.

```bash
tianyi/platforms/Ascend_910B/seedvr2_comfy/run.sh --video /workspace/tianyi/models/seedvr2_comfy/road-motion.mp4 --output-dir /outputs/seedvr2
tianyi/platforms/Ascend_910B/seedvr2_comfy/run.sh --evaluate
```

The [evaluation](../../../../evaluation/reds_seedvr_comfy/) downloads all 100 frames of [REDS](https://huggingface.co/datasets/snah/REDS) validation clip 027 and reports PSNR and SSIM.
