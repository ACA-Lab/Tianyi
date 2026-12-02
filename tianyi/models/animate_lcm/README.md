# AnimateLCM

The A100 evaluation used the epiCRealism base, the AnimateLCM motion adapter, and the publisher’s LCM LoRA at weight 0.8. The FP16 pipeline runs six linear-beta LCM steps with guidance 2.0, VAE slicing and CPU offload. Each request produces 16 frames at 512 × 512. [Publisher checkpoint](https://huggingface.co/wangfuyun/AnimateLCM/tree/3d4d00fc113225e1040f4d3bec504b6ec750c10c)

```sh
bash tianyi/models/animate_lcm/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/animate_lcm/sample.mp4
```

All 15 videos from `M002214-t2v-04` decoded at 10 fps on one A100. The mean across the 16 VBench dimensions was **0.709262**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model animate_lcm
```
