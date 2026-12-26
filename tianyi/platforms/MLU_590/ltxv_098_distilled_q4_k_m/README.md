# LTX-Video 0.9.8 Distilled Q4_K_M on MLU590

[LTX-Video 0.9.8 Distilled Q4_K_M](https://huggingface.co/QuantStack/LTXV-13B-0.9.8-distilled-GGUF/tree/78b86e5a8fb04a3867296a35b83bf1d5c62927c4) generates a 768 × 512 clip with the 13B Q4_K_M model and a Q8 T5 encoder. The first eight steps use the requested seed. After upscaling, four tiled refinement steps use the fixed seed 1252.

## Inference

The runner downloads the pinned weights and uses the [A100 workflow](../../../models/ltxv_098_distilled_q4_k_m/workflow.json).

Example input · [bear.jpg](../../../models/ltxv_098_distilled_q4_k_m/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/ltxv_098_distilled_q4_k_m/run.sh \
  --image /workspace/tianyi/models/ltxv_098_distilled_q4_k_m/bear.jpg \
  --prompt 'A bear in the water' \
  --seed 42 --output /outputs/ltxv_098_distilled_q4_k_m/sample.mp4
```

## VBench I2V

The evaluator downloads the [15 reference images and prompts](../../../../evaluation/vbench_i2v/README.md) and generates a clip for each pair.
The archived clips contain 97 frames at 1280 × 852 and 24 fps.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltxv_098_distilled_q4_k_m
```

The mean across ten dimensions was **0.843418** on MLU590 and **0.845488** on A100.
Per-dimension scores are in `outputs/ltxv_098_distilled_q4_k_m/vbench-i2v15-mlu590/vbench_metrics.json`.
