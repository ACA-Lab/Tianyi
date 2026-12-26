# FLUX Ghibli Art on MetaX C500

Ghibli Art is a FLUX.1-dev LoRA for hand-painted animation illustrations. Both platforms use BF16 with model CPU offload, 512 × 512 images, 20 Flow Match Euler steps, guidance 3.5, a 256-token limit, and a seeded GPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned base model and LoRA on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) · [Ghibli Art adapter](https://huggingface.co/strangerzonehf/Flux-Ghibli-Art-LoRA/tree/630f917695e95761916fe3de995f79d80ead9994)

```sh
bash tianyi/platforms/MUXI_C500/strangerzone_flux_ghibli_art/run.sh \
  --prompt 'a hand-painted cottage on a windy hillside' --seed 42 --output /outputs/cottage.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.89375** on C500 and **0.8875** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_ghibli_art
```
