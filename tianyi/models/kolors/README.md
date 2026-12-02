# Kolors

The A100 benchmark loaded the released ChatGLM text encoder, UNet and VAE in FP16 with model CPU offload. It generated 512 × 512 images using the Euler scheduler, 25 steps, guidance scale 5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/Kwai-Kolors/Kolors/tree/59e638b67119d3b8e74c3f4905c6572deb4dbfbc) · [Archived ModelScope revision](https://modelscope.cn/models/Kwai-Kolors/Kolors/files?Revision=8824df85cf53482448f8bca1efa805f9b1625cfa) · [Generation settings](config.json)

```bash
bash tianyi/models/kolors/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/kolors/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.65**, with 76 of 80 single-object prompts and 7 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model kolors
```
