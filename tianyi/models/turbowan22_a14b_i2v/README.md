# TurboWan 2.2 A14B I2V

The two quantized noise experts share a four-step ODE schedule. The sampler selects a resolution from the input image’s aspect ratio. [Publisher checkpoint](https://huggingface.co/TurboDiffusion/TurboWan2.2-I2V-A14B-720P/tree/70fc21458d4f75befc76d6243aa68441bcd15904) · [TurboDiffusion implementation](https://github.com/thu-ml/TurboDiffusion/tree/e3d61360b0eeab60c5cd09ff7d6c1020cccc80b2)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/turbowan22_a14b_i2v/run.sh --image /workspace/tianyi/models/turbowan22_a14b_i2v/bear.jpg --prompt 'A bear fishing in a stream' --seed 42 --output /outputs/turbowan22_a14b_i2v/sample.mp4
```

Run `M002105-i2v-03` used one A100 and seeds 42–56. All 15 clips decoded at 960 × 960, with 81 frames at 16 fps. The mean across 10 VBench-I2V dimensions was **0.795785915907018**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model turbowan22_a14b_i2v
```
