# R3GAN FFHQ 256

Generate 256 × 256 portraits on one A100 with the unconditional EMA checkpoint and the PyTorch reference operators. [Model](https://huggingface.co/brownvc/R3GAN-FFHQ-256x256) · [Author code](https://github.com/brownvc/R3GAN)

```sh
GPU_ID=0 bash tianyi/models/r3gan_ffhq256/run.sh --seed 42 --output-dir /outputs/r3gan_ffhq256
```

The archived evaluation used 100 generated images and 63 Wikimedia Commons event portraits. Full-sample KID was **0.04739692844231014**. [Evaluation and image credits](../../../evaluation/commons_event_portraits/README.md)

```sh
GPU_ID=0 python3 evaluation/clean_fid/evaluate.py --model r3gan_ffhq256
```
