# SD 1.5 DALLE-2

The archived A100 run loaded the released Diffusers checkpoint in FP16 and decoded its latents in FP32. It generated 512 × 512 images with 50 PNDM steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/snwy/SD1.5-DALLE-2/tree/c23b1a1143e33a4cffbaa0f904342f829ffce29a) · [Generation settings](config.json)

```bash
bash tianyi/models/sd15_dalle2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd15_dalle2/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.69375**, with 79 of 80 single-object prompts and 8 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model sd15_dalle2
```
