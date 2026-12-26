# Waifu Diffusion v1.3 on MetaX C500

Waifu Diffusion v1.3 is a Stable Diffusion model for anime-style illustrations. The C500 launcher uses the A100 checkpoint loader on a single card. Both platforms use the original FP16 checkpoint, the same CLIP text encoder, and 20 PNDM steps with guidance 7.5 and a seeded CPU generator at 512 × 512. [Published checkpoint](https://huggingface.co/hakurei/waifu-diffusion-v1-3/tree/90a6846ef096afab7025de9572599ad532b496fa)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the checkpoint and its pinned dependencies from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/waifu_diffusion_v1_3/run.sh \
  --prompt 'a quiet seaside town in the afternoon' --seed 42 --output /outputs/town.png
```

## Evaluation

On the same 100 GenEval prompts, the C500 run scored **0.61875** and the A100 run scored **0.60000**. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model waifu_diffusion_v1_3
```
