# HunyuanVideo 1.5 LightX2V Distill on MLU590

The [four-step LightX2V checkpoint](https://huggingface.co/lightx2v/Hy1.5-Distill-Models/tree/ce7b5fa526a5d8259edf026a0d7e675c6e358848) generates a video from a prompt in BF16. The MLU runs the transformer one block at a time and keeps inactive weights in host memory.

## Inference

The command writes 81 frames at 848 × 480 and 16 fps to `outputs/swimmer.mp4`. Run from the repository root.

```bash
tianyi/platforms/MLU_590/hunyuan_video15_lightx2v_distill/run.sh \
    --prompt "a person swimming in ocean" --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

The [VBench subset](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts with seeds 42–56. The example above uses the first prompt. Each prompt produces one video.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model hunyuan_video15_lightx2v_distill
```

The mean across 16 dimensions was 0.749234 on MLU590 and 0.782061 on A100.
