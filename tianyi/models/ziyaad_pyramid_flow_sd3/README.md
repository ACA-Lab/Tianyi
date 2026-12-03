# Ziyaad30 Pyramid-Flow SD3

Generate 121 frames at 640 × 384 and 24 fps with the BF16 384p model. This checkpoint uses sequential CPU offload. The recorded sampler added 1e−4 to the covariance diagonal and drew independent 2 × 2 noise blocks in a single batch. [Weights](https://huggingface.co/Ziyaad30/Pyramid-Flow-sd3/tree/f5b42aacaee5aed51b2e908bd2cf79df029a4ca8) · [Pyramid-Flow](https://github.com/jy0205/Pyramid-Flow)

```sh
bash tianyi/models/ziyaad_pyramid_flow_sd3/run.sh --prompt "a person swimming in ocean" --seed 42 --output /outputs/ziyaad_pyramid_flow_sd3.mp4
```

VBench scored all 15 videos across 16 dimensions. The archived mean was **0.732256**. [VBench protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ziyaad_pyramid_flow_sd3
```
