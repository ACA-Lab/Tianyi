# Volodymyr Butterfly DDPM

Generate 64 × 64 butterfly images with the unconditional DDPM using 1,000 steps. The [published checkpoint](https://huggingface.co/Volodymyr/diffusion-on-pokemon-subset/tree/cf041fa7ee6fc53c95ef7445819eac1086aea4dc) retains the original repository name.

```bash
bash tianyi/models/volodymyr_butterfly_ddpm/run.sh --seed 42 --count 4 --output-dir /outputs/butterflies
```

See the [iNaturalist evaluation](../../../evaluation/inat_butterfly/) for the full 100-image batch and scores.
