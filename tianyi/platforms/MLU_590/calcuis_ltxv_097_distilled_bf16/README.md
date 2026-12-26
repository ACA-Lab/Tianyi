# Calcuis LTX-Video 0.9.7 Distilled BF16 on MLU590

This ComfyUI workflow animates a reference image with the 13B BF16 LTX-Video transformer, the FP16 T5 encoder and the distilled VAE. It generates 49 frames at 768 × 448 and encodes the resulting clip at 24 fps. Inference uses eight LCM steps and CFG 1. [Checkpoint](https://huggingface.co/calcuis/ltxv0.9.7-gguf/tree/bdb1fa3e05fd67d0c25385a65837f43f9a2ab200) · [Workflow](../../../models/calcuis_ltxv_097_distilled_bf16/workflow.json)

Example input · [bear.jpg](../../../models/calcuis_ltxv_097_distilled_bf16/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/calcuis_ltxv_097_distilled_bf16/run.sh \
  --image /workspace/tianyi/models/calcuis_ltxv_097_distilled_bf16/bear.jpg \
  --prompt 'A bear in the water' \
  --seed 42 --output /outputs/calcuis_ltxv_097_distilled_bf16/bear.mp4
```

The 15-clip VBench I2V run averaged **0.793062** on MLU590 and **0.793244** on A100 across 10 dimensions.

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model calcuis_ltxv_097_distilled_bf16
```
