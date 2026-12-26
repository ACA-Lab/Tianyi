# Realistic Vision v1.3 on MetaX C500

[Realistic Vision v1.3](https://huggingface.co/SG161222/Realistic_Vision_V1.3)
generates photographic images from text. The [workflow](workflow.json)
starts at 512 × 512, doubles the latent resolution with bilinear interpolation
and refines the image at denoise strength 0.35. Both passes use the same seed,
25 DPM++ 2M Karras steps and guidance 7.

## Inference

Follow the [C500 setup](../README.md#setup) and run from the repository root.
The first run downloads the [pinned checkpoint](config.json) from Hugging Face.
The UNet and text encoder use FP16. The VAE decodes the image in FP32.

```sh
bash tianyi/platforms/MUXI_C500/realistic_vision_v1_3/run.sh \
  --prompt "Photo of a green bicycle leaning against a brick wall" \
  --seed 42 --output /outputs/realistic-vision-v1-3.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141 and scores the final 1024 × 1024 images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_vision_v1_3
```
