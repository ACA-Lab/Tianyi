# Canopus FLUX UltraRealism 2.0 on MetaX C500

Canopus is a FLUX.1-dev LoRA for generating photorealistic images from text. C500 shares the A100 loader and settings, including BF16 with model CPU offload, 512 × 512 pixels, 20 steps, guidance 3.5, and a 256-token T5 limit. [Canopus adapter](https://huggingface.co/prithivMLmods/Canopus-LoRA-Flux-UltraRealism-2.0/tree/34a63fefe46adf114a0f18d811d75b9241da6b10) · [FLUX.1-dev weights](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned base from ModelScope and the LoRA from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/canopus_flux_ultrarealism_2/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The 100-prompt GenEval run scored **0.875** on C500 and **0.89375** on A100. Both use the same prompts and seeds. Each platform draws the latents on its own GPU. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model canopus_flux_ultrarealism_2
```
