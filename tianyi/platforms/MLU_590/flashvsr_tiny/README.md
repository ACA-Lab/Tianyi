# FlashVSR Tiny on MLU590

FlashVSR Tiny restores video at 4× scale in one denoising step. The runner downloads the pinned [FlashVSR weights](https://huggingface.co/JunhaoZhuang/FlashVSR/tree/e66dcfc0e155367370871f6e59fd0805b16093e1). The MLU adapter uses the author's block selection and runs sparse attention through PyTorch SDPA.

```sh
bash tianyi/platforms/MLU_590/flashvsr_tiny/run.sh \
    --input /outputs/low-resolution.mp4 --output /outputs/restored.mp4 --seed 42
```

```sh
python3 evaluation/reds_flashvsr/evaluate_MLU590.py --model flashvsr_tiny
```

The [REDS evaluation](../../../../evaluation/reds_flashvsr/README.md) downloads validation sequence 027. It restores and decodes the three overlapping clips, then measures RGB PSNR and grayscale SSIM across 100 frames.
