# LTXV 0.9.5 Q3_K_S on Ascend 910B

The first run downloads the [GGUF checkpoint](https://huggingface.co/city96/LTX-Video-0.9.5-gguf/tree/bf43fb5d0e340b5791bdf217f785a418770d281b), T5 encoder and VAE from Hugging Face. The [workflow](../../../models/ltxv_095_q3_k_s/workflow.json) generates 97 frames at 768 × 512 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltxv_095_q3_k_s/run.sh \
    --image /workspace/tianyi/models/ltxv_095_q3_k_s/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The ten dimensions averaged **0.802663** on 910B and **0.821534** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model ltxv_095_q3_k_s
```
