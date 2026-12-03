# Z-Image-Turbo SDNQ uint4 SVD r32

Load the author’s quantized transformer and text encoder with SDNQ 0.2.6. The archived A100 run used BF16 computation, model CPU offload and SDNQ’s eager matrix kernels. The archived run used 1024 × 1024 images, 9 steps, guidance 0 and a CPU generator. [Checkpoint](https://modelscope.cn/models/Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32/files?Revision=3d962627c7d9bcd05a84d0c8ddc85faab18af007) · [Quantizer](https://pypi.org/project/sdnq/0.2.6/) · [Configuration](config.json)

```sh
bash tianyi/models/z_image_turbo_sdnq_uint4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/z_image_turbo_sdnq_uint4/bench.png
```

GenEval accepted 79/80 single-object images and 18/20 two-object images. Mean category accuracy was **0.94375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model z_image_turbo_sdnq_uint4
```
