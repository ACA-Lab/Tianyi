# Wan2.2-Fun-5B-Control on Ascend 910B

The [weights](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control/tree/b8bc1a65ab71d054ba4636dc0dac104aa4df2686) download on first use. The input image sets the appearance and VideoX-Fun’s `asset/pose.mp4` supplies the motion. Output is 121 frames at 704 × 1280 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan22_fun_5b_control/run.sh \
    --image /workspace/tianyi/models/wan22_fun_5b_control/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.830783** on 910B and **0.829293** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan22_fun_5b_control
```
