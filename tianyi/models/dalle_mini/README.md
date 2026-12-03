# DALL-E Mini

The original Flax DalleBart sampler uses FP16 and condition scale 10 on one A100. The ImageNet VQGAN decoder produces 256 × 256 RGB images. [Checkpoint](https://huggingface.co/dalle-mini/dalle-mini/tree/b379105618f722c8b215efb98c6b0b58e2cf9ea2) · [Decoder](https://huggingface.co/dalle-mini/vqgan_imagenet_f16_16384/tree/9f990ec03ea054204706013e2176bbb498ebc387)

```sh
bash tianyi/models/dalle_mini/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Run `M000435-t2i-01` accepted 74/80 single-object and 2/20 two-object images for a GenEval100 score of **0.5125**. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model dalle_mini
```
