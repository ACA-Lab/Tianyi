# Protogen v2.2 on MetaX C500

Protogen v2.2 is a Stable Diffusion checkpoint for text-to-image generation. C500 uses the same FP16 Diffusers components and bundled VAE as A100. Both platforms generate 512 × 512 images with 50 PNDM steps, guidance 7.5, and a seeded CPU generator. [Published model](https://huggingface.co/darkstorm2150/Protogen_v2.2_Official_Release/tree/043ab2cb4cfab11404b8fa9cd683b12118920c00)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned weights and configuration from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/protogen_v2_2/run.sh \
  --prompt 'a portrait beside a rain-streaked window' --seed 42 --output /outputs/portrait.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.74375** on C500 and **0.76875** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model protogen_v2_2
```
