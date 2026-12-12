# HunyuanVideo 1.5 720p I2V on MLU590

[HunyuanVideo 1.5](https://huggingface.co/hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_i2v) animates a reference image from a text prompt. Both platforms use [Tencent's native sampler](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/tree/60783e704160023913bee78f0b47036d393d4dfa) with 50 steps, guidance 6 and flow shift 7. The 720p preset follows the input aspect ratio, so square VBench images produce 960 × 960 videos.

## Inference

Place an image at `outputs/input.jpg`. The first run downloads the [checkpoints and text encoders](../../../models/hunyuan_video15_720p_i2v/config.json) from Hugging Face and ModelScope. One MLU590 runs the BF16 transformer with FlashAttention 2 and the FP16 VAE. While one transformer block runs, the next block transfers from host memory.

```bash
bash tianyi/platforms/MLU_590/hunyuan_video15_720p_i2v/run.sh --image /outputs/input.jpg --prompt 'A train crosses a bridge' --seed 42 --output /outputs/hunyuan-video15.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) generates 15 videos, each with 121 frames at 24 fps. The mean over ten dimensions was **0.852270** on MLU590 and **0.829877** on A100.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model hunyuan_video15_720p_i2v
```
