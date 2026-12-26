# LongCat-Video on MLU590

[LongCat-Video](https://huggingface.co/meituan-longcat/LongCat-Video/tree/03b55529b1d1d4045f5fbe14d65c8c6e8116b278) generates a 480p video from text. The MLU590 version runs on one card with BF16 weights, 50 flow-matching steps and guidance 4.

## Inference

The command writes 93 frames at 832 × 480 and 15 fps to `outputs/swimmer.mp4`. Run from the repository root.

```bash
tianyi/platforms/MLU_590/longcat_video/run.sh \
    --prompt "a person swimming in ocean" --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

The [VBench subset](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts with seeds 42–56. The example above uses the first prompt. Each prompt produces one video.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model longcat_video
```

The mean across 16 dimensions was 0.737594 on MLU590 and 0.707948 on A100.
