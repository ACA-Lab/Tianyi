# Dreamlike Diffusion 1.0 on MetaX C500

Dreamlike Diffusion 1.0 is a Stable Diffusion 1.5 fine-tune for artistic text-to-image generation. C500 shares the A100 FP16 pipeline. Both platforms use 512 × 512 output, 50 DDIM steps, guidance 7.5, an empty negative prompt, and a seeded CPU generator. [Model card and weights](https://huggingface.co/dreamlike-art/dreamlike-diffusion-1.0/tree/9fb5a6463bf79d81152e715e8d2a8b988f96c790)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned Diffusers components from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/dreamlike_diffusion_1_0/run.sh \
  --prompt 'a dreamlike painting of an observatory above the clouds' \
  --seed 42 --output /outputs/observatory.png
```

## Evaluation

Mean category accuracy over the same 100 GenEval prompts was **0.68750** on C500 and **0.68125** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamlike_diffusion_1_0
```
