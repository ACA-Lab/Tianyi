# DALL-E Mini on MetaX C500

DALL-E Mini generates 256 × 256 images by sampling image tokens and decoding them with VQGAN. The C500 runner opens the same public Flax weights as A100. It runs BART dense layers in FP16 and normalization and VQGAN in FP32. Both platforms use the original 256-draw sampler with condition scale 10. On C500, JAX samples on CPU. [DALL-E Mini weights](https://huggingface.co/dalle-mini/dalle-mini/tree/b379105618f722c8b215efb98c6b0b58e2cf9ea2) · [VQGAN weights](https://huggingface.co/dalle-mini/vqgan_imagenet_f16_16384/tree/9f990ec03ea054204706013e2176bbb498ebc387)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the two checkpoints. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/dalle_mini/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The evaluator scores object presence and counts on the 100 fixed GenEval prompts. C500 scored **0.48750** and A100 scored **0.51250**. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dalle_mini
```
