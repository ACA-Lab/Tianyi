# FastGAN Few-Shot Universe

Generate 1024 × 1024 astronomy images on one A100 with the HugGAN generator. The pinned public release contains the checkpoint used in the archived run. [Model](https://huggingface.co/huggan/fastgan-few-shot-universe/tree/803e4d48ccece45a699d04bed973fdca992e3e40)

```sh
GPU_ID=0 bash tianyi/models/fastgan_universe/run.sh --seed 42 --output-dir /outputs/fastgan_universe
```

The archived evaluation compared 100 generated images with 45 curated NASA observations. Clean-FID KID was **0.08559120036742697**. [Evaluation and image credits](../../../evaluation/nasa_universe/README.md)

```sh
GPU_ID=0 python3 evaluation/clean_fid/evaluate.py --model fastgan_universe
```
