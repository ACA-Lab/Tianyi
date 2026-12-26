# OpenJourney on MetaX C500

OpenJourney is a Stable Diffusion checkpoint for text-to-image generation. C500 reuses the A100 FP16 inference pipeline and its published safety checker. Both platforms generate 512 × 512 images with 50 PNDM steps, guidance 7.5, and a seeded GPU generator. [Published model](https://huggingface.co/prompthero/openjourney/tree/f4572661b028c732b2b97c8fbdc32fa5db3afe03)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned model from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/openjourney/run.sh \
  --prompt 'an illustration of a moonlit forest' --seed 42 --output /outputs/forest.png
```

## Evaluation

With the shared GenEval scorer, the archived 100-prompt outputs scored **0.59375** on C500 and **0.61875** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openjourney
```
