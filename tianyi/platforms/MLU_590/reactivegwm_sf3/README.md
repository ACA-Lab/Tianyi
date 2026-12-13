# ReactiveGWM SF3 Transfer on MLU590

ReactiveGWM animates a fighting game scene from a starting image, a prompt and a
sequence of player actions. The [six examples](https://github.com/YeyingLab/ReactiveGWM/tree/2d30f7a81507d9ba32edbbfadf412c77202a6280/inference/examples/SF3)
cover control, defense and offense. The launcher downloads the
[SF3 Transfer checkpoint](https://huggingface.co/YeyingLab/ReactiveGWM-Models)
and [Wan 2.2 encoder and VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)
at the revisions in [config.json](../../../models/reactivegwm_sf3/config.json).

## Inference

Run the first case from the repository root with the shared MLU590 image.
Omit `--positions 0` to run all six in order.

```bash
bash tianyi/platforms/MLU_590/reactivegwm_sf3/run.sh --positions 0 --output-dir /outputs/reactivegwm_sf3
```

Each clip has 101 frames at 832 × 480 and 20 fps. The model runs in BF16 on
MLU590. The CPU computes the timestep embeddings and rotary positions to
preserve the original FP64 and complex128 calculations.

## Evaluation

```bash
python3 evaluation/reactivegwm_sf3/evaluate_MLU590.py --model reactivegwm_sf3
```

The evaluation generates all six clips with seeds 42–47, 30 steps, CFG 5 and
action CFG 1. It reports the mean VBench-I2V `i2v_subject` score in
`outputs/reactivegwm_sf3/sf3-mlu590/vbench_i2v_metrics.json`. This measures
subject consistency. It does not measure whether the players follow each action.
