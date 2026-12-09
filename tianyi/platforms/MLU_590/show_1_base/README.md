# Show-1 Base on MLU590

Show-1 generates low-resolution video keyframes from text, interpolates them, and uses pixel and latent diffusion to upscale the sequence. The five-stage cascade runs in FP16 on one MLU590 and writes 29 frames at 576 × 320 and 8 fps. The launcher downloads the same pinned checkpoints used by the [A100 entry](../../../models/show_1_base/).

## Inference

Accept the [DeepFloyd IF-II-L terms](https://huggingface.co/DeepFloyd/IF-II-L-v1.0) and set `HF_TOKEN` to a token with access. Then run from the repository root.

```bash
bash tianyi/platforms/MLU_590/show_1_base/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/show-1.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model show_1_base
```

The evaluator generates the same 15 VBench clips and reports the mean of 16 dimensions.
