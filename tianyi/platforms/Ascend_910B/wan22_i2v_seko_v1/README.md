# Wan2.2 I2V Seko V1 on Ascend 910B

The runner downloads [Wan2.2 I2V A14B](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B/tree/206a9ee1b7bfaaf8f7e4d81335650533490646a3) and the [Seko V1 LoRAs](https://huggingface.co/lightx2v/Wan2.2-Lightning/tree/18bccf8884ec0a078eed79785eb4ef13ea16ce1e). Each expert runs two steps at LoRA strength 1.0.

```bash
bash tianyi/platforms/Ascend_910B/wan22_i2v_seko_v1/run.sh \
    --image /workspace/tianyi/models/wan22_i2v_seko_v1/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/bear.mp4
```

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan22_i2v_seko_v1
```

On 15 [VBench I2V pairs](../../../../evaluation/vbench_i2v/), the mean across 10 dimensions was **0.794383** on 910B and **0.792110** on A100.
