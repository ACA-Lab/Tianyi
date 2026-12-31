# SkyReels-V2 I2V 540P Q3_K_S on Ascend 910B

The runner downloads the [SkyReels Q3_K_S checkpoint](https://huggingface.co/wsbagnsv1/SkyReels-V2-I2V-14B-540P-GGUF) and [Wan components](../../../models/skyreels_v2_i2v_540p_q3_k_s/config.json). It keeps decoded weights in CPU memory and saves 49 frames at 832 × 480 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/skyreels_v2_i2v_540p_q3_k_s/run.sh \
    --image /workspace/tianyi/models/skyreels_v2_i2v_540p_q3_k_s/reference.jpg \
    --prompt "The camera slowly moves forward." --seed 42 --output /outputs/clip.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.761911** on 910B and **0.760449** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model skyreels_v2_i2v_540p_q3_k_s
```
