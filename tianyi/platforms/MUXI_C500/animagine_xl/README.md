# Animagine XL on MetaX C500

[Animagine XL](https://huggingface.co/Linaqruf/animagine-xl) is a Stable Diffusion XL
model for anime illustrations. The first run downloads the FP16 weights from
Hugging Face.

## Inference

Build the [shared C500 image](../README.md#setup) and set
`MUXI_RENDER_DEVICE` to the assigned render node.

```sh
bash tianyi/platforms/MUXI_C500/animagine_xl/run.sh \
  --prompt 'masterpiece, best quality, a mountain observatory above the clouds' \
  --seed 42 --output /outputs/animagine_xl/observatory.png
```

The [preset](config.json) uses the author's negative prompt, 50 Euler ancestral
steps and guidance 12. SDXL uses a 4096 × 4096 source size and a 1024 × 1024
target size. The pipeline embeds an invisible watermark in the output.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for each
of the first 100 prompts using CPU seeds 42–141. The detector runs on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model animagine_xl
```
