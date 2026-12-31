# Wan2.1 I2V 14B with LightX2V on Ascend 910B

LightX2V downloads [Wan2.1 I2V 14B](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P/tree/6b73f84e66371cdfe870c72acd6826e1d61cf279) and offloads transformer blocks to CPU. The square [bear image](../../../models/wan21_lightx2v_i2v_14b/bear.jpg) produces 81 frames at 624 × 624 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan21_lightx2v_i2v_14b/run.sh \
    --image /workspace/tianyi/models/wan21_lightx2v_i2v_14b/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.825145** on 910B and **0.802810** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan21_lightx2v_i2v_14b
```
