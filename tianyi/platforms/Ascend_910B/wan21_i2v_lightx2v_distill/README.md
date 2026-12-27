# Wan2.1 I2V LightX2V Distill on Ascend 910B

The runner downloads [Wan2.1 I2V 14B](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P) and the [rank-64 LoRA](https://huggingface.co/lightx2v/Wan2.1-I2V-14B-480P-StepDistill-CfgDistill-Lightx2v). Four DMD2 steps produce 81 frames at 16 fps.

```sh
bash tianyi/platforms/Ascend_910B/wan21_i2v_lightx2v_distill/run.sh \
    --image /workspace/tianyi/models/wan21_i2v_lightx2v_distill/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/bear.mp4
```

Run the 15 [VBench I2V cases](../../../../evaluation/vbench_i2v/) at 624 × 624.

```sh
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan21_i2v_lightx2v_distill
```
