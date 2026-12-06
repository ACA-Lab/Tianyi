# Animagine XL 3.1 on MetaX C500

Animagine XL 3.1 generates anime-style images from text. The C500 runner uses the original FP16 SDXL pipeline at 832 × 1216 with 28 Euler ancestral steps, guidance 7 and a CUDA seed. It downloads the pinned model on first use. [Animagine XL 3.1 weights](https://huggingface.co/cagliostrolab/animagine-xl-3.1/tree/483f0c322568ed13697ed01dd0be07204746d12b)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/animagine_xl_3_1/run.sh \
  --prompt "An anime illustration of a bench in a garden" --seed 42 \
  --output /outputs/animagine.png
```

## Evaluation

The 100-prompt GenEval run scored **0.8125** on C500 and **0.8375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model animagine_xl_3_1
```
