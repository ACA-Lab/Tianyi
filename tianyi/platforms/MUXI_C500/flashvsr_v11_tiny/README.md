# FlashVSR v1.1 Tiny on MetaX C500

FlashVSR v1.1 Tiny restores and upscales video by 4× using a causal projection of the low-resolution frames. The C500 and A100 runs use the same BF16 checkpoint, one diffusion step and guidance scale 1. C500 evaluates the source model's block mask with PyTorch SDPA. [Model weights](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1/tree/27561b186ded3402d7c975f4fd722e2885b6135f)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to your allocated render node and put the source video in the host's `outputs` directory. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/flashvsr_v11_tiny/run.sh --input /outputs/input.mp4 --output /outputs/flashvsr_v11.mp4 --seed 42
python3 evaluation/reds_flashvsr/evaluate_MUXIC500.py --model flashvsr_v11_tiny
```

The REDS evaluation scores all 100 frames of validation sequence 027 after decoding the generated MP4 windows. Mean RGB PSNR was **20.4159 dB** on C500 and **20.4090 dB** on A100. [Evaluation](../../../../evaluation/reds_flashvsr)
