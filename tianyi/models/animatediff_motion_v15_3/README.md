# AnimateDiff Motion Adapter v1.5-3

Sample 16 frames at 384 × 384 on one A100. The archived run used Realistic Vision V5.1, the MSE VAE and 25 Euler ancestral steps in FP16. The output frame rate is 10 fps. [Motion adapter](https://huggingface.co/guoyww/animatediff-motion-adapter-v1-5-3/tree/2e8139b1d1269fd8a21deb96ad19455e187692eb) · [Weights and settings](config.json)

```sh
bash tianyi/models/animatediff_motion_v15_3/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/animatediff_motion_v15_3/sample.mp4
```

The complete 15-prompt evaluation scored **0.652487** across the 16 VBench dimensions. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model animatediff_motion_v15_3
```
