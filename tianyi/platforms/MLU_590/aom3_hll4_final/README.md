# AOM3 HLL4 Final on MLU590

[AOM3 HLL4 Final](https://huggingface.co/hollowstrawberry/holotard/tree/30323ed714a1ac4f22ea11be2e49f19be7f06545)
is a Stable Diffusion 1.x checkpoint for text-to-image generation. It uses the
checkpoint’s UNet and VAE with an external CLIP-L text encoder. The
[A100 settings](../../../models/aom3_hll4_final/config.json) specify 512 × 512
images, 20 PNDM steps and guidance 7.5.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
Weights and tokenizer files come from Hugging Face. If an FP16 decode returns
only NaNs, the VAE retries the same latent in FP32 and stays in FP32 for the
rest of the batch.

```bash
tianyi/platforms/MLU_590/aom3_hll4_final/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for each of
the first 100 prompts on MLU590, with seeds 42–141. The CPU detector scores
80 single-object and 20 two-object images. The overall score averages the two
category accuracies.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model aom3_hll4_final
```
