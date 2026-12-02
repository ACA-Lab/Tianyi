# Sammod

The A100 benchmark used the released Stable Diffusion pipeline in FP16 at 512 × 512 with 25 PNDM steps, guidance scale 7.5 and a seeded CUDA generator. All 100 prompts used the negative prompt `blurry, deformed, text, watermark`. [Model release](https://huggingface.co/jinofcoolnes/sammod/tree/79620ff04b240bc3b2331d22b32dcf0d4e64db40) · [Generation settings](config.json)

```bash
bash tianyi/models/sammod/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sammod/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.73125**, with 77 of 80 single-object prompts and 10 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model sammod
```
