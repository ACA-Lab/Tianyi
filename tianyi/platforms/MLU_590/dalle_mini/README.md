# DALL·E Mini on MLU590

DALL·E Mini uses a DalleBart transformer to predict 256 image tokens and a VQGAN decoder to produce a 256 × 256 image. The MLU590 launcher runs the min-dalle PyTorch port with conditioning scale 10 and samples from the full image vocabulary. [DalleBart weights](https://huggingface.co/dalle-mini/dalle-mini/tree/b379105618f722c8b215efb98c6b0b58e2cf9ea2) · [VQGAN weights](https://huggingface.co/dalle-mini/vqgan_imagenet_f16_16384/tree/9f990ec03ea054204706013e2176bbb498ebc387)

## Inference

The shared image downloads the two original Flax checkpoints and converts them on first use. Set `HF_HOME` to place the source and conversion cache on your data disk.

```sh
bash tianyi/platforms/MLU_590/dalle_mini/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/dalle_mini/bench.png
```

## Evaluation

GenEval generates images for the first 100 prompts on MLU590 and scores them on CPU. The archived run scored **0.5**.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model dalle_mini
```
