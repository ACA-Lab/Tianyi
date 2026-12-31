# LingBot World Base Cam NF4 on Ascend 910B

The [NF4 checkpoint](https://huggingface.co/cahlen/lingbot-world-base-cam-nf4/tree/12a8e992005c076c14e2387d5ae9bb4cf25c05d5) downloads on first use. The two experts unpack to BF16 on the CPU and take turns on one NPU. The [bear image](../../../models/lingbot_world_base_cam_nf4/bear.jpg) gives 81 frames at 624 × 624 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/lingbot_world_base_cam_nf4/run.sh \
    --image /workspace/tianyi/models/lingbot_world_base_cam_nf4/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.886402** on 910B and **0.883637** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model lingbot_world_base_cam_nf4
```
