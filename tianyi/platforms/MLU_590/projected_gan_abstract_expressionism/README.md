# Projected GAN Abstract Expressionism on MLU590

[Projected GAN Abstract Expressionism](https://huggingface.co/huggan/projected_gan_abstract_expressionism) generates 256 × 256 paintings from Gaussian noise. The [author’s generator](https://github.com/autonomousvision/projected-gan) runs in FP32. Inference downloads the checkpoint from the Hugging Face revision pinned in the [shared configuration](../../../models/projected_gan_abstract_expressionism/config.json).

## Inference

```bash
bash tianyi/platforms/MLU_590/projected_gan_abstract_expressionism/run.sh \
  --seed 42 --count 1 --output-dir /outputs/abstract
```

The first painting is saved to `outputs/abstract/0000.png`. Each additional image increments the seed by one.

## Evaluation

```bash
python3 evaluation/wikiart_style/evaluate_MLU590.py --model projected_gan_abstract_expressionism
```

The evaluator compares 100 generated paintings (seeds 42–141) with [100 WikiArt validation images](../../../../evaluation/wikiart_style/abstract_expressionism.json). Inception-v3 and KID run on MLU590. FID uses double-precision statistics on CPU.
