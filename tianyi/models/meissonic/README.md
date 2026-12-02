# Meissonic

The archived A100 benchmark used Meissonic's transformer, VQ decoder, tokenizer and masking scheduler with the LAION ViT-H/14 text encoder. Its 293 OpenCLIP text tensors map to 389 Transformers tensors by splitting query/key/value projections and transposing the text projection. At 512 × 512, latent position IDs follow the transformer's two-fold downsampling. The FP16 run used 50 steps, guidance scale 7.5 and a CPU generator. [Model release](https://huggingface.co/MeissonFlow/Meissonic/tree/7ee5068bcebaaf6165e5d77c2969aa3b38e17b38) · [LAION OpenCLIP](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/tree/1c2b8495b28150b8a4922ee1c8edee224c284c0c) · [Generation settings](config.json)

```bash
bash tianyi/models/meissonic/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/meissonic/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.48125**, with 53 of 80 single-object prompts and 6 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model meissonic
```
