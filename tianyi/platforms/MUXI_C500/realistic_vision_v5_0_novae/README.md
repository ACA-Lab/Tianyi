# Realistic Vision v5.0 on MetaX C500

[Realistic Vision v5.0](https://huggingface.co/SG161222/Realistic_Vision_V5.0_noVAE)
generates photographic images from text. The [workflow](workflow.json)
starts at 512 × 512, applies 4x-UltraSharp and resizes the result to
1024 × 1024 with Lanczos interpolation. The second pass refines it at
denoise strength 0.5. Both passes use 30 DPM++ 2M Karras steps,
guidance 5 and the same seed.

## Inference

Follow the [C500 setup](../README.md#setup) and run from the repository root.
The first run downloads the checkpoint, the [ft-MSE VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse-original)
and [4x-UltraSharp](https://huggingface.co/Kim2091/UltraSharp) from Hugging Face
at the revisions in [config.json](config.json).

```sh
bash tianyi/platforms/MUXI_C500/realistic_vision_v5_0_novae/run.sh \
  --prompt 'a photograph of ripe peaches on a kitchen table' --seed 42 --output /outputs/peaches.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141 and scores the final 1024 × 1024 images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realistic_vision_v5_0_novae
```
