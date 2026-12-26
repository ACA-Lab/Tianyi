# LTX 2.3 10Eros v1.2 GGUF on MLU590

[LTX 2.3 10Eros v1.2 GGUF](https://huggingface.co/vantagewithai/LTX2.3-10Eros-1.2-GGUF/tree/daa86eb1fcff975dfb2ffb5a74336dd5c4858850) animates a reference with a Q4_K_M transformer and the LTX-2.3 Dev VAEs. The workflow uses image strength 0.85 and samples for 30 steps at CFG 4.

## Inference

The runner downloads the pinned weights and uses the [A100 workflow](../../../models/ltx_10eros_v1_2_gguf/workflow.json).

Example input · [bear.jpg](../../../models/ltx_10eros_v1_2_gguf/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/ltx_10eros_v1_2_gguf/run.sh \
  --image /workspace/tianyi/models/ltx_10eros_v1_2_gguf/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx_10eros_v1_2_gguf/sample.mp4
```

## VBench I2V

The evaluator downloads the [15 reference images and prompts](../../../../evaluation/vbench_i2v/README.md) and generates a clip for each pair.
The archived clips contain 97 frames at 576 × 320 and 24 fps.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx_10eros_v1_2_gguf
```

The mean across ten dimensions was **0.755078** on MLU590 and **0.776457** on A100.
Per-dimension scores are in `outputs/ltx_10eros_v1_2_gguf/vbench-i2v15-mlu590/vbench_metrics.json`.
