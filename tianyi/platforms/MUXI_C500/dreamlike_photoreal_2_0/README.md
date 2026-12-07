# Dreamlike Photoreal 2.0 on MetaX C500

Dreamlike Photoreal 2.0 is a Stable Diffusion 1.5 fine-tune for photographic text-to-image generation. C500 reuses the A100 FP16 pipeline and bundled VAE. Both platforms use 512 × 512 output, 25 DDIM steps, guidance 7.5, an empty negative prompt, and a seeded CUDA generator. [Published checkpoint](https://huggingface.co/dreamlike-art/dreamlike-photoreal-2.0/tree/d9e27ac81cfa72def39d74ca673219c349f0a0d5)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned Diffusers components from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/dreamlike_photoreal_2_0/run.sh \
  --prompt 'a photograph of a tram on a rainy city street' \
  --seed 42 --output /outputs/tram.png
```

## Evaluation

Mean category accuracy over the same 100 GenEval prompts was **0.60625** on C500 and **0.63125** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamlike_photoreal_2_0
```
