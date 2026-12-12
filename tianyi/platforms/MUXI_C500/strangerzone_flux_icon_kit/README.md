# FLUX Icon Kit LoRA on MetaX C500

[Icon Kit](https://huggingface.co/strangerzonehf/Flux-Icon-Kit-LoRA/tree/79b299516171e85ffa4c860729e771287e0e7c57)
is a LoRA for drawing colorful icons with [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev).
The [sampling settings](../../../models/strangerzone_flux_icon_kit/config.json) use 28 FlowMatch Euler steps,
guidance 3.5 and a CPU generator for 1024 × 1024 images. The pipeline
runs in FP16 and decodes with an FP32 VAE.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to the allocated card's render node.
The launcher downloads FLUX.1-dev from ModelScope and Icon Kit from
Hugging Face. For a custom image, start the prompt with `Icon Kit` as
the author recommends.

```sh
bash tianyi/platforms/MUXI_C500/strangerzone_flux_icon_kit/run.sh \
  --prompt 'Icon Kit, a yellow backpack' --seed 42 --output /outputs/strangerzone_flux_icon_kit/backpack.png
```

## Evaluation

Both platforms use the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
verbatim, with seeds 42–141. The CPU evaluator reports mean accuracy across
the single-object and two-object categories.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_icon_kit
```
