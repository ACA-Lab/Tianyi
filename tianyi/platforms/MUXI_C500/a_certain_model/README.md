# A Certain Model on MetaX C500

A Certain Model is a Stable Diffusion checkpoint for text-to-image generation. C500 and A100 use the same FP16 text encoder and UNet with FP32 VAE decoding. Both produce 512 × 512 images using 50 DDIM steps, guidance 7.5, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [A Certain Model weights](https://huggingface.co/JosephusCheung/ACertainModel/tree/02fc9a2dccf7ebce834fb17f53a304dc77d679ba)

```sh
bash tianyi/platforms/MUXI_C500/a_certain_model/run.sh \
  --prompt 'a bicycle parked outside a bookshop' --seed 42 --output /outputs/bicycle.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.70625** on C500 and **0.73125** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model a_certain_model
```
