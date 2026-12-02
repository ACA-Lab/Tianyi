# Kandinsky 3

The A100 benchmark used the released FP16 variant of the T5 encoder, Kandinsky UNet and MoVQ decoder. It generated 512 × 512 images with 50 DDPM steps, guidance scale 7.5 and a seeded CPU generator. All 17 files in the pinned Hugging Face release match the ModelScope snapshot used in the original run. [Model release](https://huggingface.co/kandinsky-community/kandinsky-3/tree/bf79e6c219da8a94abb50235fdc4567eb8fb4632) · [Archived ModelScope revision](https://modelscope.cn/models/kandinsky-community/kandinsky-3/files?Revision=91e0b07ccad7380ff40e15a7fa595f700f218236) · [Generation settings](config.json)

```bash
bash tianyi/models/kandinsky_3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/kandinsky_3/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.74375**, with 79 of 80 single-object prompts and 10 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model kandinsky_3
```
