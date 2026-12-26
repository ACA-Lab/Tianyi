# SD Class Butterflies 32 on Ascend 910B

Generate one image with the [Hugging Face checkpoint](https://huggingface.co/ubermenchh/sd-class-butterflies-32) and [A100 settings](../../../models/sd_class_butterflies_32/config.json).

```bash
bash tianyi/platforms/Ascend_910B/sd_class_butterflies_32/run.sh --seed 42 --output-dir /outputs/sd_class_butterflies_32
```

Evaluate seeds 42–141 against the 70 [Imageomics test images](https://huggingface.co/datasets/imageomics/Curated_GoldStandard_Hoyal_Cuthill) with Clean-FID on CPU.

```bash
python3 -m evaluation.butterfly.evaluate_ascend910b --model sd_class_butterflies_32
```
