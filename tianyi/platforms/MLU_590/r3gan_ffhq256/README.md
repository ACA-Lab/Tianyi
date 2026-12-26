# R3GAN FFHQ 256 × 256 on MLU590

This unconditional R3GAN checkpoint generates 256 × 256 portraits. Both platforms use the publisher's EMA generator and the same NumPy seed sequence. On MLU590, each latent is cast on the CPU to the first generator stage's dtype before transfer to the card. [Checkpoint](https://huggingface.co/brownvc/R3GAN-FFHQ-256x256/tree/e7531a7070ab263b406e6b1d746638046cde741e)

## Inference

Run from the repository root with the shared MLU590 image. The launcher downloads the pinned checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/r3gan_ffhq256/run.sh \
  --seed 42 --output-dir /outputs/r3gan_ffhq256
```

## Evaluation

The benchmark compares 100 generated portraits with 63 fixed Wikimedia event portrait crops. It uses Clean-FID 0.1.35 and full-sample KID. The archived MLU590 KID was **0.04731643**. [Reference protocol](../../../../evaluation/commons_event_portraits/README.md)

```sh
python3 evaluation/commons_event_portraits/evaluate_MLU590.py --model r3gan_ffhq256
```
