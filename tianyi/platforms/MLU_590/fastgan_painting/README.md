# FastGAN Few-Shot Painting on MLU590

FastGAN Few-Shot Painting generates 1024×1024 paintings from seeded noise. Both platforms use the published FastGAN generator and the same FP32 checkpoint. [Checkpoint](https://huggingface.co/huggan/fastgan-few-shot-painting/tree/2d74d156bb01bad125b6dc62b0f75df4a8447d44)

```bash
bash tianyi/platforms/MLU_590/fastgan_painting/run.sh --seed 42 --count 1 --output-dir /outputs/fastgan_painting
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model fastgan_painting
```

The evaluation generates 100 images and computes Clean-FID and KID against 1,000 pinned WikiArt references. Both sets are resized to 256×256 using Lanczos. [WikiArt](https://huggingface.co/datasets/huggan/wikiart/tree/d559852d2b232e0fcf195e775866964f0564f2b5) · [Reference rows](../../../../evaluation/clean_fid/wikiart_paintings.csv)
