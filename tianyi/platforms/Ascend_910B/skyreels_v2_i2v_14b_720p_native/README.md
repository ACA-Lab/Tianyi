# SkyReels-V2 I2V 14B 720P on Ascend 910B

The native [SkyReels-V2 14B](https://huggingface.co/Skywork/SkyReels-V2-I2V-14B-720P/tree/641b1257f44f81f883bde5614f30b3c6054f2196) pipeline downloads the weights on first use and generates 121 frames at 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/skyreels_v2_i2v_14b_720p_native/run.sh \
    --image /workspace/tianyi/models/skyreels_v2_i2v_14b_720p_native/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.840786** on 910B and **0.860508** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model skyreels_v2_i2v_14b_720p_native
```
