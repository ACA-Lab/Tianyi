# Volodymyr Butterfly DDPM on Ascend 910B

Sample with the [Hugging Face checkpoint](https://huggingface.co/Volodymyr/diffusion-on-pokemon-subset) in 1,000 steps, up to 4 images per batch.

```bash
bash tianyi/platforms/Ascend_910B/volodymyr_butterfly_ddpm/run.sh --seed 42 --output-dir /outputs/volodymyr_butterfly_ddpm
```

Evaluate seeds 42–141 against 100 [iNaturalist observations](../../../../evaluation/inat_butterfly/references.json) with Inception FID and KID on CPU.

```bash
python3 -m evaluation.inat_butterfly.evaluate_ascend910b --model volodymyr_butterfly_ddpm
```
