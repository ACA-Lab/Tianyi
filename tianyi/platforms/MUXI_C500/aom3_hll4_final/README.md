# AOM3 HLL4 Final on MetaX C500

AOM3 HLL4 Final is a Stable Diffusion checkpoint for anime illustrations. C500 and A100 use the same FP16 checkpoint and OpenAI CLIP weights. Both generate 512 × 512 images with 20 PNDM steps, guidance 7.5, and a seeded GPU generator. The shared VAE retries an all-NaN FP16 decode in FP32 using the same latent.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned checkpoint and CLIP assets on first use. [C500 setup](../README.md#setup) · [AOM3 HLL4 Final weights](https://huggingface.co/hollowstrawberry/holotard/tree/30323ed714a1ac4f22ea11be2e49f19be7f06545/models)

```sh
bash tianyi/platforms/MUXI_C500/aom3_hll4_final/run.sh \
  --prompt 'an anime illustration of a pedestrian bridge over a canal' --seed 42 --output /outputs/canal.png
```

C500 tiles the UNet projections and computes the last three decoder normalizations from the group mean and standard deviation in FP16.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores one image per prompt for the first 100 prompts with seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model aom3_hll4_final
```
