# Shakker FLUX Add Details on MetaX C500

[Add Details](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-add-details/tree/dcc62e412091c3dd58533613f6e3801a77817680)
is a LoRA for [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
that enhances fine textures and skin detail in photographs. It needs no trigger word.
The [inference settings](config.json) fuse the adapter at strength 1.0 and
generate 768 × 1024 images in BF16 with 24 FlowMatch Euler steps and guidance 3.5.

## Inference

Run from the repository root with the [shared C500 image](../README.md#setup).
The first run downloads the base model from ModelScope and the adapter from
Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/shakker_flux_add_details/run.sh \
  --prompt 'a portrait of a ceramic artist at her workbench' --seed 42 --output /outputs/add_details.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for
each of the first 100 prompts using CPU seeds 42 through 141. It scores the
images on the same C500 and averages the two category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_add_details
```

Use the BF16 FLUX image on A100 to reproduce the 24-step run with
LoRA strength 1.0. See the [paired GenEval commands](../../../../evaluation/geneval/MUXI_C500.md#paired-shakker-flux-runs-on-a100).
