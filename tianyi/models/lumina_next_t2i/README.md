# Lumina-Next T2I

The archived A100 run used the non-EMA transformer and Gemma 2B text encoder in BF16, with the SDXL VAE in FP32. It generated 1024 × 1024 images with 60 Euler steps, guidance scale 4 and time shift 4. Accept Google’s Gemma terms and sign in to Hugging Face before downloading the text encoder. [Model release](https://huggingface.co/Alpha-VLLM/Lumina-Next-T2I/tree/61b5a5d992e22c5ef85eea398845a41ceeab4841) · [Native Lumina sampler](https://github.com/Alpha-VLLM/Lumina-T2X/tree/1c606962f95899da711633ee3a333d21c753e2d9) · [Gemma 2B release](https://huggingface.co/google/gemma-2b/tree/9cf48e52b224239de00d483ec8eb84fb8d0f3a3a) · [SDXL VAE release](https://huggingface.co/stabilityai/sdxl-vae/tree/6f5909a7e596173e25d4e97b07fd19cdf9611c76) · [Generation settings](config.json)

```bash
bash tianyi/models/lumina_next_t2i/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/lumina_next_t2i/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.69375**, with 71 of 80 single-object prompts and 10 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model lumina_next_t2i
```
