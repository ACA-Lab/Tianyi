# Wan2.1 I2V FusionX Q6_K on Ascend 910B

The runner downloads [FusionX](https://huggingface.co/QuantStack/Wan2.1_I2V_14B_FusionX-GGUF) and the [text encoder and VAE](https://huggingface.co/Comfy-Org/Wan-2.1). The [eight-step workflow](../../../models/wan21_i2v_fusionx_q6_k/workflow.json) generates 121 frames at 1024 × 576 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan21_i2v_fusionx_q6_k/run.sh \
    --image /workspace/tianyi/models/wan21_i2v_fusionx_q6_k/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/bear.mp4
```

Evaluate the 15 [VBench I2V pairs](../../../../evaluation/vbench_i2v/) on ten dimensions.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan21_i2v_fusionx_q6_k
```
