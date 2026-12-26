# MobileWan (3 steps) on MLU590

MobileWan generates short videos with a pruned Wan2.2 transformer. This entry shares the [A100 weights and sampling settings](../../../models/mobilewan_3step/README.md). It uses BF16 and three FlowMatch Euler steps, with guidance 1 and a timestep shift of 5. The MLU path constructs the schedule on the CPU and generates the initial noise on the card using the A100 Philox layout.

## Inference

```bash
bash tianyi/platforms/MLU_590/mobilewan_3step/run.sh --prompt 'A heron standing by a pond' \
    --seed 42 --output /outputs/heron.mp4
```

The script downloads the model on first use and writes an 81-frame H.264 clip at 832 × 480 and 16 fps.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model mobilewan_3step
```

The evaluator generates all 50 VBench clips with seeds 42–91, checks their frame counts and reports the mean of 16 dimensions in `outputs/mobilewan_3step/vbench-t2v50-mlu590/vbench_metrics.json`.
