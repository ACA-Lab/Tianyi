# Wan2.1 I2V FusionX Q6_K on MLU590

[FusionX](https://huggingface.co/QuantStack/Wan2.1_I2V_14B_FusionX-GGUF) animates
a still image from a text prompt. The [A100 workflow](../../../models/wan21_i2v_fusionx_q6_k/workflow.json)
uses DPM++ SDE with the beta schedule, 8 steps, CFG 1 and shift 2. Each clip has
121 frames at 1024 × 576 and 24 fps.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). Run from
the repository root. The first run downloads the [checkpoint, UMT5 and Wan
VAE](../../../models/wan21_i2v_fusionx_q6_k/config.json) from Hugging Face.

Example input · [bear.jpg](../../../models/wan21_i2v_fusionx_q6_k/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/wan21_i2v_fusionx_q6_k/run.sh \
  --image /workspace/tianyi/models/wan21_i2v_fusionx_q6_k/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/fusionx.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 image and prompt
pairs with seeds 42–56. The evaluator scores the H.264 clips across ten dimensions,
including camera motion.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_i2v_fusionx_q6_k
```
