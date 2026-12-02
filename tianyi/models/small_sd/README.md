# Small Stable Diffusion

The archived A100 run loaded the released Diffusers components in FP16. It generated 512 × 512 images with the DEIS multistep scheduler, 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/segmind/small-sd/tree/f8b087e68071a29bbe85a4b07e6e1e8998d59aa7) · [Generation settings](config.json)

```bash
bash tianyi/models/small_sd/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/small_sd/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.7375**, with 78 of 80 single-object prompts and 10 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model small_sd
```
