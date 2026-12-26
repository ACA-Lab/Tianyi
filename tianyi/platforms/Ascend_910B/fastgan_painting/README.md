# FastGAN Painting on Ascend 910B

Generate a 1024 × 1024 image with the [HugGAN checkpoint](https://huggingface.co/huggan/fastgan-few-shot-painting/tree/2d74d156bb01bad125b6dc62b0f75df4a8447d44).

```bash
bash tianyi/platforms/Ascend_910B/fastgan_painting/run.sh --seed 42 --output-dir /outputs/fastgan_painting
```

Compare 100 samples with 1,000 WikiArt paintings at 256 × 256 using Clean-FID and KID.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model fastgan_painting
```
