# Z-Image-Turbo SDNQ uint4 on Ascend 910B

The [rank-32 checkpoint](https://modelscope.cn/models/Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32/files?Revision=3d962627c7d9bcd05a84d0c8ddc85faab18af007) uses BF16 computation and CPU offload. It generates a 1024 × 1024 image in 9 steps.

```bash
bash tianyi/platforms/Ascend_910B/z_image_turbo_sdnq_uint4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.94375**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model z_image_turbo_sdnq_uint4
```
