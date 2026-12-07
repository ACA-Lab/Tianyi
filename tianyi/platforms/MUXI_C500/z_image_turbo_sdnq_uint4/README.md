# Z-Image-Turbo SDNQ uint4 SVD r32

This Z-Image-Turbo checkpoint uses SDNQ uint4 weights and rank-32 SVD for the transformer and text encoder. C500 and A100 use SDNQ's PyTorch eager kernels, BF16 computation and model CPU offload. Both generate 1024 × 1024 images in 9 steps with guidance 0 and a seeded CPU generator. [Public weights](https://modelscope.cn/models/Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32/files?Revision=3d962627c7d9bcd05a84d0c8ddc85faab18af007)

Build the shared C500 image and select the assigned render node. The launcher downloads the quantized checkpoint from ModelScope. [C500 setup](../whitebox_cartoonizer/README.md)

```bash
bash tianyi/platforms/MUXI_C500/z_image_turbo_sdnq_uint4/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

GenEval uses the first 100 prompts with seeds 42 through 141. The accepted C500 run scored **0.95** with 80/80 single-object and 18/20 two-object prompts correct. [Evaluation protocol](../../../../evaluation/geneval/README.md)

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_turbo_sdnq_uint4
```
