# Motif-Video 2B on MLU590

[Motif-Video 2B](https://huggingface.co/Motif-Technologies/Motif-Video-2B/tree/6748a1f5861a859aca13b30a0c65dd6f9942ca35) is a text-to-video diffusion model. This configuration runs in BF16 on one MLU590 and generates 121 frames at 1280 × 736 and 24 fps with 50 FlowMatch Euler steps.

## Inference

Run from the repository root. The first run downloads the model from Hugging Face. The command writes `outputs/swimming.mp4` with the default output mount.

```sh
bash tianyi/platforms/MLU_590/motif_video_2b/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

The evaluator generates clips for 15 VBench prompts and averages the 16 dimension scores. It writes `vbench_metrics.json` under `outputs/motif_video_2b/vbench-t2v15-mlu590/`. The archived MLU590 score was **0.578698**.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model motif_video_2b
```
