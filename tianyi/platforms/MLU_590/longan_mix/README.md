# LonganMix on MLU590

[LonganMix](https://huggingface.co/Hemlok/LonganMix/tree/c25a6485de91149a00f5f159618c8882056f5576) is a Stable Diffusion checkpoint based on 7th_Layer for anime-style illustrations. The runner uses the [A100 configuration](../../../models/longan_mix/config.json) and loads the text encoder, U-Net and VAE in FP16. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise.

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the Diffusers components from Hugging Face.

```sh
MLU_CARD=0 tianyi/platforms/MLU_590/longan_mix/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image per prompt on MLU590. The CPU detector scores 80 single-object and 20 two-object images. The final score averages the two group accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model longan_mix
```

Images and metrics go to `outputs/longan_mix/geneval100-mlu590/`.
