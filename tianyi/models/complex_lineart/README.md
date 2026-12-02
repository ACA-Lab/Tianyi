# Complex Lineart

The archived A100 run loaded the released Diffusers UNet, CLIP text encoder, VAE and PNDM scheduler. It generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/Conflictx/Complex-Lineart/tree/dde442f43c4a71c0d0c1ca943f2d26c7b721d445) · [Generation settings](config.json)

```bash
bash tianyi/models/complex_lineart/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/complex_lineart/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.375**, with 48 of 80 single-object prompts and 3 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model complex_lineart
```
