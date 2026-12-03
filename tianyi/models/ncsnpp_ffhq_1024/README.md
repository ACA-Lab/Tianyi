# NCSN++ FFHQ 1024

Generate unconditional 1024 × 1024 portraits with the NCSN++ U-Net and variance-exploding score scheduler. Each image starts from CPU-seeded noise and runs 2,000 steps in FP32. [Checkpoint](https://huggingface.co/google/ncsnpp-ffhq-1024/tree/9f964ad575b55e4d29a4fa5fe6b6e6f51955a0f0)

```sh
bash tianyi/models/ncsnpp_ffhq_1024/run.sh --seed 42 --output-dir /outputs/ffhq
python3 evaluation/clean_fid/evaluate.py --model ncsnpp_ffhq_1024
```

One A100 generated 100 images from seeds 42–141. Against 96 Wikimedia Commons portraits, Clean-FID was **185.649812** and polynomial KID was **0.095364**. The evaluation used CPU Inception features with batch size 32 and KID seed 42. [Reference portraits](../../../evaluation/commons_portraits/README.md) · [Scoring](../../../evaluation/clean_fid/README.md)
