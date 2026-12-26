# Lumina-Next T2I

Lumina-Next T2I generates images from text using a NextDiT transformer and the Gemma 2B text encoder in BF16, with the SDXL VAE in FP32. Both platforms use the native Euler sampler with 60 steps, guidance 4 and time shift 4 at 1024 × 1024. [Published weights](https://huggingface.co/Alpha-VLLM/Lumina-Next-T2I/tree/61b5a5d992e22c5ef85eea398845a41ceeab4841) · [Gemma access](https://huggingface.co/google/gemma-2b/tree/9cf48e52b224239de00d483ec8eb84fb8d0f3a3a)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. Accept the Gemma terms on Hugging Face and set `HF_TOKEN` before running the launcher.

```sh
bash tianyi/platforms/MUXI_C500/lumina_next_t2i/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/lumina-next.png
```

The separate GenEval evaluator runs 100 fixed prompts with CUDA seeds 42–141. With the same scorer, the archived images scored 0.6625 on C500 and 0.69375 on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model lumina_next_t2i
```
