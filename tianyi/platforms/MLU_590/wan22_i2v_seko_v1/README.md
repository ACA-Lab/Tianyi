# Wan2.2 I2V Seko V1 on MLU590

[Wan2.2 I2V Seko V1](https://huggingface.co/lightx2v/Wan2.2-Lightning/tree/18bccf8884ec0a078eed79785eb4ef13ea16ce1e) uses two rank-64 adapters for Wan2.2. LightX2V runs four steps at guidance 1 and switches from the high-noise expert to the low-noise expert after step two. The MLU path uses real-valued rotary embeddings.

## Inference

The runner downloads the pinned weights and uses the [A100 configuration](../../../models/wan22_i2v_seko_v1/config.json).

Example input · [bear.jpg](../../../models/wan22_i2v_seko_v1/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/wan22_i2v_seko_v1/run.sh \
  --image /workspace/tianyi/models/wan22_i2v_seko_v1/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan22_i2v_seko_v1/sample.mp4
```

## VBench I2V

The evaluator downloads the [15 reference images and prompts](../../../../evaluation/vbench_i2v/README.md) and generates a clip for each pair.
The archived clips contain 81 frames at 960 × 960 and 16 fps.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan22_i2v_seko_v1
```

The mean across ten dimensions was **0.774607** on MLU590 and **0.792110** on A100.
Per-dimension scores are in `outputs/wan22_i2v_seko_v1/vbench-i2v15-mlu590/vbench_metrics.json`.
