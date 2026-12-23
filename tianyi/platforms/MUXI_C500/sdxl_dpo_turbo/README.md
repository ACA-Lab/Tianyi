# SDXL DPO Turbo on MetaX C500

[SDXL DPO Turbo](https://huggingface.co/thibaud/sdxl_dpo_turbo/tree/dc2cc23979a6bab82905ec6354fbd34aa82ad813)
combines SDXL Turbo and SDXL DPO for text-to-image generation.
It uses eight inference steps, guidance 5 and a CPU generator to produce
1024 × 1024 images.

## Inference

Build the [shared C500 image](../README.md#setup) and set
`MUXI_RENDER_DEVICE` to your card's render node. The first run downloads
the FP16 checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/sdxl_dpo_turbo/run.sh \
  --prompt 'a photo of a station clock at dusk' --seed 42 --output /outputs/clock.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141 and averages the single-object and two-object scores.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_dpo_turbo
```
