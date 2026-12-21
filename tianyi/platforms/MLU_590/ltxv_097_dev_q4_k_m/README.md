# LTX-Video 0.9.7 Dev Q4_K_M on MLU590

[LTX-Video 0.9.7 Dev Q4_K_M](https://huggingface.co/ThePun1sher/ltxv-13b-0.9.7-dev-GGUF/tree/6c1d62ab2f33f8f0dc1fc525153ff73290ffb503) uses the 13B Dev model with the Dynamic STG preset and image strength 0.8. The sampler takes 30 Euler steps on the beta schedule. FFmpeg writes H.264 video at 10 Mbps.

## Inference

Save the reference image as `outputs/reference.jpg` and run from the repository root.
The runner downloads the pinned weights and uses the [A100 workflow](../../../models/ltxv_097_dev_q4_k_m/workflow.json).

```bash
bash tianyi/platforms/MLU_590/ltxv_097_dev_q4_k_m/run.sh \
  --image /outputs/reference.jpg --prompt 'A brown bear follows a fish through the water.' \
  --seed 42 --output /outputs/ltxv_097_dev_q4_k_m/sample.mp4
```

## VBench I2V

The evaluator downloads the [15 reference images and prompts](../../../../evaluation/vbench_i2v/README.md) and generates a clip for each pair.
The archived clips contain 97 frames at 768 × 512 and 24 fps.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltxv_097_dev_q4_k_m
```

The mean across ten dimensions was **0.817430** on MLU590 and **0.816880** on A100.
Per-dimension scores are in `outputs/ltxv_097_dev_q4_k_m/vbench-i2v15-mlu590/vbench_metrics.json`.
