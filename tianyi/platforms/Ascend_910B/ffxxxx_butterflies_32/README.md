# ffxxxx/sd-class-butterflies-32 on Ascend 910B

Sample one image at a time with the [Hugging Face checkpoint](https://huggingface.co/ffxxxx/sd-class-butterflies-32) and 1,000 DDPM steps.

```bash
bash tianyi/platforms/Ascend_910B/ffxxxx_butterflies_32/run.sh --seed 42 --output-dir /outputs/ffxxxx_butterflies_32
```

Clean-FID compares 100 samples (seeds 42–141) with the 70 [Imageomics test images](https://huggingface.co/datasets/imageomics/Curated_GoldStandard_Hoyal_Cuthill) resized to 32 × 32. CPU scoring gave FID 336.9885 and KID 0.355619.

```bash
python3 -m evaluation.butterfly.evaluate_ascend910b --model ffxxxx_butterflies_32
```
