# Wan2.2 I2V Arcshot LoRA on Ascend 910B

The [Wan2.2 experts](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B/tree/206a9ee1b7bfaaf8f7e4d81335650533490646a3) and [Arcshot adapter](https://huggingface.co/wangkanai/wan22-fp16-i2v-loras/blob/1dba40bd61be9efac20cafa5b32e9f232bc32eef/loras/wan/wan22-camera-arcshot-rank16-v2-high.safetensors) download on first use. The adapter runs on the high-noise expert for the first 20 of 40 steps. Each clip has 33 frames at 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan22_i2v_arcshot/run.sh \
    --image /workspace/tianyi/models/wan22_i2v_arcshot/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.831287** on 910B and **0.848701** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan22_i2v_arcshot
```
