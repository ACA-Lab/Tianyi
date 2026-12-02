# PRX 1024 T2I Beta

The A100 run combined the released transformer, T5Gemma encoder, VAE, tokenizer and flow-matching scheduler on one GPU in BF16. It generated 1024 × 1024 images with 28 steps, guidance scale 5 and a seeded CUDA generator. [Model release](https://huggingface.co/Photoroom/prx-1024-t2i-beta/tree/0370504b9a433fbdff814b8fcba9da03bf72a7a3) · [Generation settings](config.json)

```bash
bash tianyi/models/prx_1024_t2i_beta/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/prx_1024_t2i_beta/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.94375**, with 79 of 80 single-object prompts and 18 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model prx_1024_t2i_beta
```
