# Animagine XL 4.0 on MetaX C500

[Animagine XL 4.0](https://huggingface.co/cagliostrolab/animagine-xl-4.0)
is an SDXL model for anime-style illustrations. The shared C500 image
downloads the Diffusers components from Hugging Face on first use.

## Generate an image

Set `MUXI_RENDER_DEVICE` to the allocated card's render node and run from
the repository root.

```sh
bash tianyi/platforms/MUXI_C500/animagine_xl_4_0/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The [A100 benchmark configuration](../../../models/animagine_xl_4_0/config.json)
uses FP16, 768 × 768 pixels, 20 Euler ancestral steps and guidance 7.
The model card recommends 28 steps and guidance 5 for general use.

## Evaluate

[GenEval](../../../../evaluation/geneval/README.md) scores 100 images
generated with seeds 42–141. The final score averages single-object and
two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model animagine_xl_4_0
```
