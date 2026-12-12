# Wan2.1 Fun Control VBench evaluation

Generate the WebP with the [C500 inference command](../../tianyi/platforms/MUXI_C500/wan21_fun_control_14b_q4_k_m/README.md).
The scorer decodes all 49 frames, writes a lossless FFV1 clip, and reports
the mean of nine VBench visual-quality dimensions. Its output includes
the individual scores and the decoded frame count.

With the published pose clip, the same CPU evaluator scored C500
**0.70521** and A100 **0.70992**, a **0.66%** relative difference.

```sh
TIANYI_MUXI_PYTHONPATH=/opt/tianyi/vbench-runtime/lib/python3.10/site-packages \
  bash scripts/run_muxic500.sh --cpu -m evaluation.wan21_fun_control_vbench.evaluate_MUXIC500 \
  --video /outputs/generated.webp --output /outputs/vbench_metrics.json \
  --prompt 'A person dances on a stage, full-body view.'
```
