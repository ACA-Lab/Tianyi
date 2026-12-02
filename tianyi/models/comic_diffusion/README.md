# Comic Diffusion

The archived A100 benchmark used the released CLIP text encoder and tokenizer and the PNDM scheduler. It used the 100 original English GenEval prompts and generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/ogkalu/Comic-Diffusion/tree/ff684f581ab24e094e2055d9422e9ee076d139a8) · [Generation settings](config.json)

```bash
bash tianyi/models/comic_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/comic_diffusion/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.5875**, with 78 of 80 single-object prompts and 4 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model comic_diffusion
```
