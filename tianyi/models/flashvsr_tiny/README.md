# FlashVSR v1 Tiny

This one-step video restoration model uses a streaming diffusion transformer, a buffered low-resolution projector and the tiny conditional decoder. The recorded A100 run used BF16, 4× scaling, CFG 1 and locality-constrained sparse attention. [Model weights](https://huggingface.co/JunhaoZhuang/FlashVSR/tree/e66dcfc0e155367370871f6e59fd0805b16093e1) · [FlashVSR](https://github.com/OpenImagingLab/FlashVSR/tree/cf910c61a60733e610e9c6e8b607f80c3a6c202b)

Example input · [compressed-road.mp4](compressed-road.mp4)

```sh
bash tianyi/models/flashvsr_tiny/run.sh --input /workspace/tianyi/models/flashvsr_tiny/compressed-road.mp4 --output /outputs/restored.mp4 --seed 42
python3 evaluation/reds_flashvsr/evaluate.py --model flashvsr_tiny
```

On 100 frames of REDS validation sequence 027, the restored MP4s scored **19.838405 dB** mean RGB PSNR and **0.458596** mean grayscale SSIM. Bicubic upsampling scored 25.022946 dB and 0.734060 on the same crop. [Evaluation protocol](../../../evaluation/reds_flashvsr/README.md)
