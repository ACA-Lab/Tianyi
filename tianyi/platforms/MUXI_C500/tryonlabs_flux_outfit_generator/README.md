# TryOnLabs FLUX Outfit Generator on MetaX C500

The [Outfit Generator LoRA](https://huggingface.co/tryonlabs/FLUX.1-dev-LoRA-Outfit-Generator)
adapts [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
to generate images of clothing from text descriptions. The launcher downloads
both sets of weights on first use.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. Run from the
repository root to save the image in `outputs/outfit.png`.

```sh
bash tianyi/platforms/MUXI_C500/tryonlabs_flux_outfit_generator/run.sh \
    --prompt "a green linen jacket over a white shirt" --seed 42 \
    --output /outputs/outfit.png
```

## Evaluation

The [GenEval comparison](../../../../evaluation/geneval/README.md) uses the
first 100 prompts with CPU seeds 42–141. Both platforms use the
[author's settings](https://github.com/tryonlabs/FLUX.1-dev-LoRA-Outfit-Generator/blob/9f62e6e9d65943db52c494bcd73999fa76d98836/app.py)
for FP16 generation at 1024 × 1024 with 40 steps and guidance 4.5.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model tryonlabs_flux_outfit_generator
```
