# Wan2.1 I2V 14B 480p on Ascend 910B

The [checkpoint](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P-Diffusers/tree/b184e23a8a16b20f108f727c902e769e873ffc73) downloads on first use. With model CPU offload, the [bear image](../../../models/wan21_i2v_14b_480p/bear.jpg) produces 81 frames at 624 × 624 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan21_i2v_14b_480p/run.sh \
    --image /workspace/tianyi/models/wan21_i2v_14b_480p/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.729646** on 910B and **0.767572** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan21_i2v_14b_480p
```
