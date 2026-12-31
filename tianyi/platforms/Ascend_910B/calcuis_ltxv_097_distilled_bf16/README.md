# Calcuis LTX-Video 0.9.7 Distilled BF16 on Ascend 910B

The first run downloads the [GGUF checkpoint](https://huggingface.co/calcuis/ltxv0.9.7-gguf/tree/bdb1fa3e05fd67d0c25385a65837f43f9a2ab200), T5 encoder and VAE from Hugging Face. The [workflow](../../../models/calcuis_ltxv_097_distilled_bf16/workflow.json) generates 49 frames at 768 × 448 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/calcuis_ltxv_097_distilled_bf16/run.sh \
    --image /workspace/tianyi/models/calcuis_ltxv_097_distilled_bf16/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The ten dimensions averaged **0.793941** on 910B and **0.793244** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model calcuis_ltxv_097_distilled_bf16
```
