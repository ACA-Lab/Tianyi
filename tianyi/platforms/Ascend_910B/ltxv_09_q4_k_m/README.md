# LTXV 0.9 Q4_K_M on Ascend 910B

The first run downloads the [GGUF checkpoint](https://huggingface.co/city96/LTX-Video-gguf/tree/5483c60ee17af446cbbdb95a939946ae4747b648), T5 encoder and VAE from Hugging Face. The [workflow](../../../models/ltxv_09_q4_k_m/workflow.json) generates 97 frames at 768 × 512 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltxv_09_q4_k_m/run.sh \
    --image /workspace/tianyi/models/ltxv_09_q4_k_m/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The ten dimensions averaged **0.797844** on 910B and **0.795413** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model ltxv_09_q4_k_m
```
