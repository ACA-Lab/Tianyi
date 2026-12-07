# DreamShaper XL v2 Turbo on MetaX C500

DreamShaper XL v2 Turbo is an SDXL checkpoint for text-to-image generation. C500 uses the A100 pipeline with FP16 weights and FP16 VAE decoding. The shared acceptance settings are 512 × 512 output, 50 Euler steps, guidance 7.5, and a seeded CPU generator. [Published model](https://huggingface.co/Lykon/dreamshaper-xl-v2-turbo/tree/f70ad5bce436c640d23fc02cd0a6ccc787280b6e)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned model from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/dreamshaper_xl_v2_turbo/run.sh \
  --prompt 'a mountain cabin with warm light in the windows' --seed 42 --output /outputs/cabin.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.80000** on C500 and **0.77500** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamshaper_xl_v2_turbo
```
