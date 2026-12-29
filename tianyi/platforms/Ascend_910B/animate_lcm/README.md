# AnimateLCM on Ascend 910B

The runner downloads [epiCRealism](https://huggingface.co/emilianJR/epiCRealism/tree/6522cf856b8c8e14638a0aaa7bd89b1b098aed17) and the [AnimateLCM adapter and LoRA](https://huggingface.co/wangfuyun/AnimateLCM/tree/3d4d00fc113225e1040f4d3bec504b6ec750c10c). Six LCM steps produce 16 frames at 512 × 512 and 10 fps.

```sh
bash tianyi/platforms/Ascend_910B/animate_lcm/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

Score the 15 [VBench T2V](../../../../evaluation/vbench_t2v/) clips on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model animate_lcm
```
