# AbsoluteReality v1.8.1 on MetaX C500

AbsoluteReality is a Stable Diffusion model for generating photorealistic images from text. C500 reuses the A100 loader with the published FP16 components and bundled VAE. Both platforms use 512 × 512 output, 50 DDIM steps, guidance 7.5, and a seeded CPU generator. [Published model](https://huggingface.co/digiplay/AbsoluteReality_v1.8.1/tree/c8b43b47c1183704fce43d512d496304dc9c23df)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned model from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/absolute_reality_v1_8_1/run.sh \
  --prompt 'a photograph of a brick house after rain' --seed 42 --output /outputs/house.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.87500** on C500 and **0.85000** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model absolute_reality_v1_8_1
```
