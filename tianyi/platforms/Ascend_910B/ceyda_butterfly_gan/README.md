# Ceyda Butterfly GAN on Ascend 910B

Generate one 512 × 512 image with [Ceyda's weights](https://huggingface.co/ceyda/butterfly_cropped_uniq1K_512).

```bash
bash tianyi/platforms/Ascend_910B/ceyda_butterfly_gan/run.sh --seed 42 --output-dir /outputs/butterfly
```

Evaluate seeds 42–141 against the 70 [Imageomics test images](https://huggingface.co/datasets/imageomics/Curated_GoldStandard_Hoyal_Cuthill).
Clean-FID computes FID and KID on CPU.

```bash
python3 -m evaluation.butterfly.evaluate_ascend910b --model ceyda_butterfly_gan
```
