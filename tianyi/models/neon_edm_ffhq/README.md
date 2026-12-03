# Neon EDM FFHQ

Generate 64 × 64 portraits on one A100 with the official Neon EDM sampler. The archived run used 40 steps, a batch limit of eight and seeds 42–104. [Author code](https://github.com/VITA-Group/Neon) · [Model](https://huggingface.co/sinaalemohammad/Neon)

```sh
GPU_ID=0 bash tianyi/models/neon_edm_ffhq/run.sh --seed 42 --output-dir /outputs/neon_edm_ffhq
```

The archived evaluation used 63 generated portraits and the 63 Wikimedia event crops. Clean-FID KID was **0.2252292511160714** and auxiliary FID was **287.9610212**. KID used 100 subsets of 50 images per group with NumPy seed 42. [Evaluation and image credits](../../../evaluation/commons_event_portraits/README.md)

```sh
GPU_ID=0 python3 evaluation/clean_fid/evaluate.py --model neon_edm_ffhq
```
