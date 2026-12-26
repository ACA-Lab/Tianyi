# RomixERR Z-Image-Turbo LoRA on MetaX C500

The [RomixERR LoRA](https://huggingface.co/RomixERR/Pornmaster_v1-Z-Images-Turbo/tree/2da2579a717ecb4059963421b4f974a719f3cd64)
adapts [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6)
for text-to-image generation. C500 uses the [A100 configuration](../../../models/romixerr_z_image_turbo_lora/config.json)
with BF16 weights, model CPU offload and LoRA scale 1.

## Inference

Follow the [C500 setup](../README.md#setup) and run from the repository root.
The first run downloads the base model and adapter from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/romixerr_z_image_turbo_lora/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The [GenEval benchmark](../../../../evaluation/geneval/README.md) uses the
first 100 prompts and CPU seeds 42–141. Each prompt produces one 512 × 512
image in 16 steps with guidance 0 and the base scheduler's shift of 3.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model romixerr_z_image_turbo_lora
```
