# Phantom-Wan 1.3B on Ascend 910B

The runner downloads [Phantom](https://huggingface.co/bytedance-research/Phantom) and the [Wan2.1 VAE and text encoder](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B). Each clip has 81 frames at 832×480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/phantom_wan_1_3b/run.sh \
  --image /workspace/tianyi/models/phantom_wan_1_3b/bear.jpg \
  --prompt 'a brown bear catching a fish' --seed 42 --output /outputs/sample.mp4
```

Evaluate the 15 [VBench-I2V](../../../../evaluation/vbench_i2v/) image and prompt pairs.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model phantom_wan_1_3b
```
