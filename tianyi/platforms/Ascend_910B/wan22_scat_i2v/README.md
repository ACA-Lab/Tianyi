# Wan2.2 Scat I2V on Ascend 910B

The runner downloads [Wan2.2 I2V](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers/tree/596658fd9ca6b7b71d5057529bbf319ecbc61d74) and the [high- and low-noise adapters](https://huggingface.co/obsxrver/wan2.2-i2v-scat/tree/bb69bcfa78357408904ed820413bb286fff559f4). Eight UniPC steps produce nine frames at 448 × 256 and 8 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan22_scat_i2v/run.sh \
    --image /workspace/tianyi/models/wan22_scat_i2v/bear.jpg \
    --prompt "a brown bear in the water with a fish in its mouth" --seed 42 --output /outputs/bear.mp4
```

Score the 15 [VBench I2V](../../../../evaluation/vbench_i2v/) clips.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan22_scat_i2v
```
