# DALL-E Mega

The original Flax DalleBart sampler uses FP16 and condition scale 10 on one A100. The ImageNet VQGAN decoder produces 256 × 256 RGB images. [Checkpoint](https://huggingface.co/dalle-mini/dalle-mega/tree/be8f4b3c6fd45793a2d6a61caa85b5cc051f1c07) · [Decoder](https://huggingface.co/dalle-mini/vqgan_imagenet_f16_16384/tree/9f990ec03ea054204706013e2176bbb498ebc387)

```sh
bash tianyi/models/dalle_mega/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Run `M000434-t2i-08` accepted 77/80 single-object and 7/20 two-object images for a GenEval100 score of **0.65625**. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model dalle_mega
```
