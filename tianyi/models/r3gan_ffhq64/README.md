# R3GAN FFHQ 64

Generate 64 × 64 portraits on one A100 with the unconditional EMA checkpoint and the PyTorch reference operators. [Model](https://huggingface.co/brownvc/R3GAN-FFHQ-64x64) · [Author code](https://github.com/brownvc/R3GAN)

```sh
GPU_ID=0 bash tianyi/models/r3gan_ffhq64/run.sh --seed 42 --output-dir /outputs/r3gan_ffhq64
```

The archived evaluation used 100 native 64 × 64 generated images and 63 Wikimedia Commons event portraits cropped to 256 × 256. Clean-FID resizes both sets to 299 × 299 for feature extraction. Full-sample KID was **0.22004618078765636**. [Evaluation and image credits](../../../evaluation/commons_event_portraits/README.md)

```sh
GPU_ID=0 python3 evaluation/clean_fid/evaluate.py --model r3gan_ffhq64
```
