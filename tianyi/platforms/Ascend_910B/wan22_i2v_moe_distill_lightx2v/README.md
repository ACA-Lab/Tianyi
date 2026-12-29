# Wan2.2 I2V MoE Distill on Ascend 910B

The runner downloads [Wan2.2 I2V A14B](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B) and the [two LightX2V experts](https://huggingface.co/lightx2v/Wan2.2-I2V-A14B-Moe-Distill-Lightx2v). Each expert runs two steps to generate an 81-frame clip at 16 fps.

```sh
bash tianyi/platforms/Ascend_910B/wan22_i2v_moe_distill_lightx2v/run.sh \
    --image /workspace/tianyi/models/wan22_i2v_moe_distill_lightx2v/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/bear.mp4
```

Run the 15 [VBench I2V cases](../../../../evaluation/vbench_i2v/) at 960 × 960.

```sh
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan22_i2v_moe_distill_lightx2v
```
