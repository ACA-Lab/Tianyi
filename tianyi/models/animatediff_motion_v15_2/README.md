# AnimateDiff Motion Adapter v1.5-2

Sample 16 frames at 512 × 512 on one A100. The archived run used Realistic Vision V5.1, the EMA VAE and 25 DDIM steps in FP32. The output frame rate is 8 fps. [Motion adapter](https://huggingface.co/guoyww/animatediff-motion-adapter-v1-5-2/tree/6167b88ffe39b4441fdf2113e77b99a6f56b7906) · [Weights and settings](config.json)

```sh
bash tianyi/models/animatediff_motion_v15_2/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/animatediff_motion_v15_2/sample.mp4
```

The complete 15-prompt evaluation scored **0.747763** across the 16 VBench dimensions. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model animatediff_motion_v15_2
```
