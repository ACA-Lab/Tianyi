# FlashVSR v1.1 Tiny

This one-step video restoration model uses a streaming diffusion transformer, a causal low-resolution projector and the tiny conditional decoder. The recorded A100 run used BF16, 4× scaling, CFG 1 and locality-constrained sparse attention. [Model weights](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1/tree/27561b186ded3402d7c975f4fd722e2885b6135f) · [FlashVSR](https://github.com/OpenImagingLab/FlashVSR/tree/cf910c61a60733e610e9c6e8b607f80c3a6c202b)

Example input · [compressed-road.mp4](compressed-road.mp4)

```sh
bash tianyi/models/flashvsr_v11_tiny/run.sh --input /workspace/tianyi/models/flashvsr_v11_tiny/compressed-road.mp4 --output /outputs/restored.mp4 --seed 42
python3 evaluation/reds_flashvsr/evaluate.py --model flashvsr_v11_tiny
```

On 100 frames of REDS validation sequence 027, the restored MP4s scored **20.408978 dB** mean RGB PSNR and **0.510957** mean grayscale SSIM. [Evaluation protocol](../../../evaluation/reds_flashvsr/README.md)
