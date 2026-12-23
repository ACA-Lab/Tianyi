# Kenshi 01 on MetaX C500

[Kenshi 01](https://huggingface.co/SweetLuna/Kenshi) is a Stable Diffusion 1.5
model for anime illustrations. The runner downloads `KENSHI01_Pruned.safetensors`
and the SD 1.5 configuration from Hugging Face. The text encoder and U-Net
run in FP16, and the VAE decodes in FP32.

## Inference

Build the [shared C500 image](../README.md#setup) and set `MUXI_RENDER_DEVICE`
to the assigned render node.

```sh
bash tianyi/platforms/MUXI_C500/kenshi_01_clipfix/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/kenshi.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with CPU seeds 42–141. The [preset](config.json) uses 50 PNDM steps,
guidance 7.5 and 512 × 512 output.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kenshi_01_clipfix
```
