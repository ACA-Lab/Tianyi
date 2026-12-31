# Wan2.2 I2Pee V4 on Ascend 910B

The [Wan2.2 experts](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B/tree/206a9ee1b7bfaaf8f7e4d81335650533490646a3), [text encoder and VAE](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d), and [V4 adapters](https://huggingface.co/obsxrver/wan2.2-i2v-blink-piss/tree/61bee84142c12a430fb90e8ea94aa90b172901fb) download on first use. The [bear example](../../../models/wan22_i2pee_v4/bear.jpg) produces 81 frames at 480 × 832 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan22_i2pee_v4/run.sh \
    --image /workspace/tianyi/models/wan22_i2pee_v4/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.882229** on 910B and **0.880137** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan22_i2pee_v4
```
