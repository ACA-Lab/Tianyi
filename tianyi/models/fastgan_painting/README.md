# FastGAN Few-Shot Painting

Generate 1024 × 1024 paintings on one A100 with the original HugGAN generator. [Model](https://huggingface.co/huggan/fastgan-few-shot-painting)

```sh
GPU_ID=0 bash tianyi/models/fastgan_painting/run.sh --seed 42 --output-dir /outputs/fastgan_painting
```

Evaluate 100 seeded outputs against the 1,000 frozen WikiArt references. Both groups are resized to 256 × 256 with Lanczos. The archived FID was **232.0704317877609** and KID was **0.0875742940143624**. The evaluation reads the recorded rows from the [reference manifest](../../../evaluation/clean_fid/wikiart_paintings.csv). It recreates the dataset viewer JPEGs from Parquet before resizing. The reference subset was screened for overlap with the training set. [WikiArt](https://huggingface.co/datasets/huggan/wikiart/tree/d559852d2b232e0fcf195e775866964f0564f2b5)

```sh
GPU_ID=0 python3 evaluation/clean_fid/evaluate.py --model fastgan_painting
```
