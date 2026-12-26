# Protogen Infinity on MetaX C500

Protogen Infinity is a Stable Diffusion checkpoint for text-to-image generation. Both platforms use the same FP16 checkpoint and bundled VAE, generate 512 × 512 images, and sample with 50 PNDM steps, guidance 7.5, and a seeded CPU generator. C500 computes one UNet downsampling convolution in FP32 and returns its activations in FP16. [Published checkpoint](https://huggingface.co/darkstorm2150/Protogen_Infinity_Official_Release/tree/1b82f8760aa3478f30d1845d2a0c1c554f158e75)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers components from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/protogen_infinity/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The 100-prompt GenEval run scored **0.76875** on C500 and **0.77500** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model protogen_infinity
```
