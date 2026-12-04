# Kairos 4B 480p Pretrained

Generate 640 × 480 video with the [Kairos pretrained checkpoint](https://huggingface.co/ACERobotics/kairos-sensenova-4B-480P-pretrained). The runner downloads the pinned Kairos, Qwen2.5-VL AWQ and Wan2.1 VAE checkpoints. It uses one A100, BF16 diffusion, the source's 50-step schedule and tiled VAE decode. As in the original run, each request includes the author's warmup call before the saved 81-frame clip at 16 fps.

```bash
bash tianyi/models/kairos_pretrained_480p/run.sh \
    --prompt "A waterfall cascades down a high cliff" \
    --output outputs/waterfall.mp4
```

The archived run scored **0.591414** across 16 [VBench dimensions](../../../evaluation/vbench_t2v/) using the frozen 15 prompts.

```bash
python3 evaluation/vbench_t2v/evaluate.py --model kairos_pretrained_480p
```
