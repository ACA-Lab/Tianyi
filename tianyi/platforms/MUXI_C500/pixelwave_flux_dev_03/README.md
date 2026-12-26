# PixelWave FLUX.1-dev 03 on MetaX C500

[PixelWave](https://huggingface.co/mikeyandfriends/PixelWave_FLUX.1-dev_03)
is a FLUX.1-dev fine-tune for text-to-image generation. The
[ComfyUI workflow](workflow.json) uses the BF16 checkpoint, DPM++ 2M
and the SGM Uniform schedule. It generates 1024 × 1024 images in 30 steps
with FLUX guidance 3.5 and sampler CFG 1.

## Inference

Build the [shared C500 image](../README.md#setup) and set
`MUXI_RENDER_DEVICE` to the card's render node. Accept the
[FLUX.1-dev terms](https://huggingface.co/black-forest-labs/FLUX.1-dev)
and set `HF_TOKEN` for access to the VAE. The launcher downloads the
[model and encoders](config.json) from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/pixelwave_flux_dev_03/run.sh \
    --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the same workflow
on the first 100 prompts with seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixelwave_flux_dev_03
```
