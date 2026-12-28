# URSA-0.6B-FSQ320 on Ascend 910B

The runner downloads the [checkpoint](https://huggingface.co/BAAI/URSA-0.6B-FSQ320) and adds `motion=9.0, ` to each prompt. The token sampler requires an x86-64 CPU with AVX-512F and AVX-512DQ.

```bash
bash tianyi/platforms/Ascend_910B/ursa_06b_fsq320/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

The [VBench proxy](../../../../evaluation/vbench_t2v/) scores 15 clips of 49 frames at 512 × 320 and 12 fps.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model ursa_06b_fsq320
```
