# DALL-E Mega on MetaX C500

DALL-E Mega generates 256 × 256 images by sampling 256 image tokens and decoding them with VQGAN. C500 opens the same published Flax weights as A100 and runs the BART and VQGAN layers in PyTorch. It keeps FP16 BART dense layers and FP32 normalization and VQGAN. The original JAX sampler runs on CPU with condition scale 10, Top-K 50, and the supplied seed. [DALL-E Mega weights](https://huggingface.co/dalle-mini/dalle-mega/tree/be8f4b3c6fd45793a2d6a61caa85b5cc051f1c07) · [VQGAN weights](https://huggingface.co/dalle-mini/vqgan_imagenet_f16_16384/tree/9f990ec03ea054204706013e2176bbb498ebc387)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the two checkpoints from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/dalle_mega/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The evaluator generates one image for each of the 100 fixed GenEval prompts and scores object presence and counts. C500 scored **0.63125** and A100 scored **0.65625**. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dalle_mega
```
