# SeedVR2 Video Upscaler on MLU590

The standalone SeedVR2 7B pipeline restores low-resolution video in batches of five frames. It downloads the FP16 DiT and VAE from the [authors' Hugging Face release](https://huggingface.co/numz/SeedVR2_comfyUI/tree/09ced71023636e9bc8cdf9cdecfb2625d1e691e8). Inference uses BF16 and SDPA, with the same LAB color correction and tiled VAE as the A100 run.

Place the input clip in the workspace or the mounted output directory. The command writes PNG frames at a short-side resolution of 720 pixels.

```sh
bash tianyi/platforms/MLU_590/seedvr2_comfy/run.sh \
    --video /outputs/input.mkv --output-dir /outputs/seedvr2_comfy --seed 42
```

```sh
python3 evaluation/reds_seedvr_comfy/evaluate_MLU590.py --model seedvr2_comfy
```

The evaluation downloads the 100 paired frames from REDS validation clip 027 and reports mean RGB PSNR and SSIM. See the [REDS evaluation](../../../../evaluation/reds_seedvr_comfy/README.md) for the input encoding and scoring protocol.
