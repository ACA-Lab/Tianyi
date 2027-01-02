# Dreamlike Photoreal 2.0 on MetaX C500

Dreamlike Photoreal 2.0 is a Stable Diffusion 1.5 fine-tune for photographic text-to-image generation. C500 reuses the A100 FP16 pipeline and bundled VAE. Both platforms use 512 × 512 output, 25 DDIM steps, guidance 7.5, an empty negative prompt, and a seeded CUDA generator. [Published checkpoint](https://huggingface.co/dreamlike-art/dreamlike-photoreal-2.0/tree/d9e27ac81cfa72def39d74ca673219c349f0a0d5)

## Inference

Follow the [C500 setup](../README.md#setup). The launcher downloads the pinned Diffusers components from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/dreamlike_photoreal_2_0/run.sh \
  --prompt 'a photograph of a tram on a rainy city street' \
  --seed 42 --output /outputs/tram.png
```

C500 runs the UNet projections and final convolution in fixed FP16 blocks.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) averages category accuracy over the first 100 prompts with seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamlike_photoreal_2_0
```
