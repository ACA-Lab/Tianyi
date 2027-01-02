# Midjourney v6 LoRA on MetaX C500

[Midjourney v6 LoRA](https://huggingface.co/Kvikontent/midjourney-v6)
adapts Stable Diffusion 1.5 for text-to-image generation. The first run
downloads the mj6-10 adapter, the [EMA checkpoint and configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)
and the [CLIP text encoder and tokenizer](https://huggingface.co/unsloth/FLUX.1-schnell).

## Inference

Follow the [C500 setup](../README.md#setup) and run from the repository root.
The launcher enables the A100 random stream. Both platforms use the same
[sampling settings](../../../models/midjourney_v6_lora/config.json) for FP16
inference at 512 × 512 with 20 PNDM steps and guidance 7.5.

```bash
tianyi/platforms/MUXI_C500/midjourney_v6_lora/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/midjourney_v6_lora/bench.png
```

C500 pads the low-rank feed-forward projection to 128 columns and keeps
only the original outputs before applying the second LoRA matrix.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for
each of the first 100 prompts with seeds 42–141 and scores them on the CPU.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model midjourney_v6_lora
```
