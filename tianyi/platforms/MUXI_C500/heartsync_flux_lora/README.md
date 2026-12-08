# Heartsync FLUX LoRA on MetaX C500

The Heartsync adapter fine-tunes FLUX.1-dev for text-to-image generation. Both platforms use LoRA scale 1, FP16 text encoding and denoising, and FP32 VAE decoding. The pipeline generates 1024 × 1024 images in 28 steps with guidance 3.5 and a seeded CPU generator. [Heartsync adapter](https://huggingface.co/Heartsync/Flux-NSFW-uncensored/tree/328160f16bc4072cf2bb7ee162d77f3b9b5f786c) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. The runner downloads the pinned base and adapter on first use. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/heartsync_flux_lora/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The score averages object presence and count accuracy on the 100 fixed GenEval prompts. C500 scored **0.88125** and A100 scored **0.88750**. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model heartsync_flux_lora
```
