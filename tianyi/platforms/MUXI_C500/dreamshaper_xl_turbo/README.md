# DreamShaper XL Turbo on MetaX C500

DreamShaper XL Turbo generates images from text with an SDXL pipeline. C500 reuses the A100 FP16 checkpoint and casts the scaled latents to FP32 at the VAE decoder. Both platforms use 512 × 512 output, 50 Euler steps, guidance 7.5, and a seeded CPU generator. [Published model](https://huggingface.co/Lykon/dreamshaper-xl-turbo/tree/402d2e0210f3d6ea01d91a4485869f31be633dca)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned model from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/dreamshaper_xl_turbo/run.sh \
  --prompt 'a watercolor of a lighthouse on a rocky coast' --seed 42 --output /outputs/lighthouse.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.79375** on C500 and **0.76875** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamshaper_xl_turbo
```
