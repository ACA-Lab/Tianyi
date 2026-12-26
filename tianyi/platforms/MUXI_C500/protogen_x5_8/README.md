# Protogen x5.8 on MetaX C500

Protogen x5.8 generates illustrations and stylized portraits from text. C500 uses the same Stable Diffusion loader, FP16 weights, and bundled VAE as A100. Both platforms use 512 × 512 output, 50 PNDM steps, guidance 7.5, and a seeded CPU generator. [Published model](https://huggingface.co/darkstorm2150/Protogen_x5.8_Official_Release/tree/9e9ff27a0b5bbbaaa6aa911532d8cc3624587824)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned weights and configuration from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/protogen_x5_8/run.sh \
  --prompt 'an illustration of an observatory under a starry sky' --seed 42 --output /outputs/observatory.png
```

## Evaluation

The C500 and A100 acceptance runs both scored **0.74375** on the same 100 GenEval prompts. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model protogen_x5_8
```
