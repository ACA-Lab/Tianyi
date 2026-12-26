# Projected GAN Abstract Expressionism on Ascend 910B

Generate a 256 × 256 image with the [HugGAN checkpoint](https://huggingface.co/huggan/projected_gan_abstract_expressionism).

```bash
bash tianyi/platforms/Ascend_910B/projected_gan_abstract_expressionism/run.sh --seed 42 --output-dir /outputs/projected_gan_abstract_expressionism
```

Measure FID and KID on 100 generated images against 100 [WikiArt paintings](../../../../evaluation/wikiart_style/).

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model projected_gan_abstract_expressionism
```
