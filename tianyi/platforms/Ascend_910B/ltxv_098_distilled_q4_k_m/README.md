# LTX-Video 0.9.8 Distilled Q4_K_M on Ascend 910B

The first run downloads the [GGUF checkpoint](https://huggingface.co/QuantStack/LTXV-13B-0.9.8-distilled-GGUF/tree/78b86e5a8fb04a3867296a35b83bf1d5c62927c4), Q8 T5 encoder, upscaler and VAE from Hugging Face. The [workflow](../../../models/ltxv_098_distilled_q4_k_m/workflow.json) generates 97 frames at 1280 × 852 and 24 fps. The first pass uses `--seed`. Refinement uses 1252.

```bash
bash tianyi/platforms/Ascend_910B/ltxv_098_distilled_q4_k_m/run.sh \
    --image /workspace/tianyi/models/ltxv_098_distilled_q4_k_m/bear.jpg \
    --prompt 'A bear in the water' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The ten dimensions averaged **0.846525** on 910B and **0.845488** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model ltxv_098_distilled_q4_k_m
```
