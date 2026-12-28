# FlashVSR v1.1 Tiny on Ascend 910B

Restore a video at 4× resolution in one step. The runner downloads the [BF16 model, causal projector and decoder](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/flashvsr_v11_tiny/run.sh \
    --input /workspace/tianyi/models/flashvsr_v11_tiny/compressed-road.mp4 \
    --output /outputs/restored.mp4 --seed 42
```

The [REDS evaluation](../../../../evaluation/reds_flashvsr/) downloads [sequence 027](https://huggingface.co/datasets/snah/REDS) and measures PSNR and SSIM on 100 frames.

```bash
python -m evaluation.reds_flashvsr.evaluate_ascend910b --model flashvsr_v11_tiny
```
