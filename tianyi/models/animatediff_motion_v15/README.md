# AnimateDiff Motion Adapter v1.5

Sample 16 frames at 384 × 384 on one A100. The archived run used Realistic Vision V5.1, the MSE VAE and 16 Euler ancestral steps in FP16. The output frame rate is 10 fps. [Motion adapter](https://huggingface.co/guoyww/animatediff-motion-adapter-v1-5/tree/35dbf62fc976b40acaaf51192d24c1303cfe2dfb) · [Weights and settings](config.json)

```sh
bash tianyi/models/animatediff_motion_v15/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/animatediff_motion_v15/sample.mp4
```

The complete 15-prompt evaluation scored **0.728362** across the 16 VBench dimensions. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model animatediff_motion_v15
```
