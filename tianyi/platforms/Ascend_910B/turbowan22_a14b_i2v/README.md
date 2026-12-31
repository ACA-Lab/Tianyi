# TurboWan 2.2 A14B I2V on Ascend 910B

The four-step sampler downloads both [INT8 experts](https://huggingface.co/TurboDiffusion/TurboWan2.2-I2V-A14B-720P/tree/70fc21458d4f75befc76d6243aa68441bcd15904) and the [Wan VAE and text encoder](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a). Each clip has 81 frames at 16 fps. Resolution follows the input aspect ratio.

```bash
bash tianyi/platforms/Ascend_910B/turbowan22_a14b_i2v/run.sh \
    --image /workspace/tianyi/models/turbowan22_a14b_i2v/bear.jpg \
    --prompt 'A bear fishing in a stream' --seed 42 --output /outputs/bear.mp4
```

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model turbowan22_a14b_i2v
```

On 15 [VBench I2V pairs](../../../../evaluation/vbench_i2v/), the mean across 10 dimensions was **0.778032** on 910B and **0.795786** on A100.
