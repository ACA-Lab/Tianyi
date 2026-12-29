# VDO Animov 512x on Ascend 910B

The first run downloads [VDO Animov 512x](https://huggingface.co/vdo/animov-512x/tree/b2b82ae626394cb326ad461d540a7dee4d116f6b). The clip has 8 frames at 448 × 256 and 8 fps.

```sh
bash tianyi/platforms/Ascend_910B/vdo_animov_512x/run.sh --prompt 'a person swimming in the ocean' --seed 42 --output /outputs/vdo_animov_512x/swimmer.mp4
```

Evaluate the 15 [VBench T2V prompts](../../../../evaluation/vbench_t2v/fixtures.json).

```sh
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model vdo_animov_512x
```
