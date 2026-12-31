# SkyReels-V2 I2V 1.3B 540P on Ascend 910B

The native [SkyReels-V2 1.3B](https://huggingface.co/Skywork/SkyReels-V2-I2V-1.3B-540P/tree/e86231f3882225e5a93eeec740c77bc7f01954ca) pipeline downloads the weights on first use and generates 97 frames at 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/skyreels_v2_i2v_1_3b_540p_native/run.sh \
    --image /workspace/tianyi/models/skyreels_v2_i2v_1_3b_540p_native/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.850058** on 910B and **0.850241** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model skyreels_v2_i2v_1_3b_540p_native
```
