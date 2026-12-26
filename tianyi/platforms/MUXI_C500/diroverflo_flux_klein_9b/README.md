# Diroverflo FLUX.2 Klein 9B on MetaX C500

Diroverflo is a text-to-image LoRA for FLUX.2 Klein Base 9B. The C500
runner uses the [A100 settings](../../../models/diroverflo_flux_klein_9b/config.json)
with FP16 weights and model CPU offload. It generates 512 × 512 images in
50 steps with guidance 7.5.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) and set
`MUXI_RENDER_DEVICE` to the assigned render node. Accept the
[base model terms](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3)
and set `HF_TOKEN`. The first run downloads the base model and the
[v2 adapter](https://huggingface.co/diroverflo/FLux_Klein_9B_NSFW/tree/09def2b28f05592b00abc75f4846e23938d4483f).

```sh
bash tianyi/platforms/MUXI_C500/diroverflo_flux_klein_9b/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The [GenEval run](../../../../evaluation/geneval/README.md) uses the first
100 prompts and a CPU generator with seeds 42–141. Both C500 and A100
passed 79 of 80 single-object cases and all 20 two-object cases, for a
mean category accuracy of **0.99375**.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model diroverflo_flux_klein_9b
```
