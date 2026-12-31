# Plants/sd-class-butterflies-32 on Ascend 910B

Sample with the [Hugging Face checkpoint](https://huggingface.co/Plants/sd-class-butterflies-32) in 1,000 steps per image.

```bash
bash tianyi/platforms/Ascend_910B/plants_butterflies_128/run.sh --seed 42 --output-dir /outputs/plants_butterflies_128
```

Evaluate seeds 42–141 against the 70 [Imageomics test images](https://huggingface.co/datasets/imageomics/Curated_GoldStandard_Hoyal_Cuthill) with Clean-FID on CPU.

```bash
python3 -m evaluation.butterfly.evaluate_ascend910b --model plants_butterflies_128
```
