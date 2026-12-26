# Lumina-Next T2I on MLU590

[Lumina-Next T2I](https://huggingface.co/Alpha-VLLM/Lumina-Next-T2I)
uses Gemma 2B to encode the prompt and a NextDiT transformer to generate
the image. Both run in BF16. The SDXL VAE decodes in FP32.

## Inference

Build the [shared image](../../../../dockerfiles/README.md#mlu590-images).
Accept the [Gemma terms](https://huggingface.co/google/gemma-2b) and sign in
to Hugging Face before the first run. The launcher downloads the non-EMA
checkpoint, text encoder and VAE listed in the [A100 config](../../../models/lumina_next_t2i/config.json).

```sh
bash tianyi/platforms/MLU_590/lumina_next_t2i/run.sh \
  --prompt 'a sailboat on a quiet lake at dawn' --seed 42 --output /outputs/lumina.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The [native sampler](https://github.com/Alpha-VLLM/Lumina-T2X/tree/1c606962f95899da711633ee3a333d21c753e2d9/lumina_next_t2i)
runs 60 Euler steps at 1024 × 1024 with guidance 4 and time shift 4.
MLU590 uses PyTorch scaled dot product attention and real-valued rotary embeddings.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model lumina_next_t2i
```
