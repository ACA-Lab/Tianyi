# Ziyaad30 Pyramid-Flow SD3 on MLU590

This Pyramid-Flow SD3 checkpoint generates 121 frames at 640 × 384 and
24 fps. The BF16 preset uses sequential CPU offload and the same
2 × 2 noise blocks as A100, with a covariance diagonal offset of
0.0001. The shared Pyramid-Flow launcher downloads the pinned weights.
[Weights](https://huggingface.co/Ziyaad30/Pyramid-Flow-sd3/tree/f5b42aacaee5aed51b2e908bd2cf79df029a4ca8)

```sh
bash tianyi/platforms/MLU_590/ziyaad_pyramid_flow_sd3/run.sh \
    --prompt 'A person swimming in the ocean.' --seed 42 --output /outputs/swimming.mp4
```

The VBench evaluator uses the same 15 prompts and 16 scoring dimensions
as A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ziyaad_pyramid_flow_sd3
```
