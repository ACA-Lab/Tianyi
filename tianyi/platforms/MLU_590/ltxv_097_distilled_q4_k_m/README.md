# LTX-Video 0.9.7 Distilled Q4_K_M on MLU590

[LTX-Video 0.9.7 Distilled Q4_K_M](https://huggingface.co/wsbagnsv1/ltxv-13b-0.9.7-distilled-GGUF/tree/2c526d7097e73fb5a94a2537efdc5488aee2c16d) animates a single image with eight Euler ancestral steps at guidance 1. The workflow conditions the model at 25 fps and encodes the generated frames at 24 fps with H.264 CRF 18.

## Inference

The runner downloads the pinned weights and uses the [A100 workflow](../../../models/ltxv_097_distilled_q4_k_m/workflow.json).

Example input · [bear.jpg](../../../models/ltxv_097_distilled_q4_k_m/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/ltxv_097_distilled_q4_k_m/run.sh \
  --image /workspace/tianyi/models/ltxv_097_distilled_q4_k_m/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltxv_097_distilled_q4_k_m/sample.mp4
```

## VBench I2V

The evaluator downloads the [15 reference images and prompts](../../../../evaluation/vbench_i2v/README.md) and generates a clip for each pair.
The archived clips contain 97 frames at 768 × 512 and 24 fps.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltxv_097_distilled_q4_k_m
```

The mean across ten dimensions was **0.832939** on MLU590 and **0.812328** on A100.
Per-dimension scores are in `outputs/ltxv_097_distilled_q4_k_m/vbench-i2v15-mlu590/vbench_metrics.json`.
