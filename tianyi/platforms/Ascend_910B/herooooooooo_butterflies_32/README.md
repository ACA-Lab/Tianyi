# herooooooooo/sd-class-butterflies-32 on Ascend 910B

Sample one 32 × 32 image at a time with the [Hugging Face checkpoint](https://huggingface.co/herooooooooo/sd-class-butterflies-32) and 1,000 DDPM steps.

```bash
bash tianyi/platforms/Ascend_910B/herooooooooo_butterflies_32/run.sh --seed 42 --output-dir /outputs/herooooooooo_butterflies_32
```

Evaluate seeds 42–141 against the 70 [Imageomics test images](https://huggingface.co/datasets/imageomics/Curated_GoldStandard_Hoyal_Cuthill) with Clean-FID on CPU.

```bash
python3 -m evaluation.butterfly.evaluate_ascend910b --model herooooooooo_butterflies_32
```
