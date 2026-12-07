# Protogen x3.4 on MetaX C500

Protogen x3.4 is a Stable Diffusion checkpoint for generating images from text. The C500 launcher uses the A100 inference code and the original Diffusers components in FP16, including the bundled VAE. Both platforms use 512 × 512 output, 50 PNDM steps, guidance 7.5, and a seeded CPU generator. [Published model](https://huggingface.co/darkstorm2150/Protogen_x3.4_Official_Release/tree/f2e5e212b41ddc7a71a5972346c6b0978bf7b7a2)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned model from Hugging Face on first use. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/protogen_x3_4/run.sh \
  --prompt 'a portrait beside a garden window' --seed 42 --output /outputs/portrait.png
```

## Evaluation

The C500 and A100 acceptance runs both scored **0.81875** on the same 100 GenEval prompts. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model protogen_x3_4
```
