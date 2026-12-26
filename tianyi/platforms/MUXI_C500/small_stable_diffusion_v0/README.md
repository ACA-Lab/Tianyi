# Small Stable Diffusion v0 on MetaX C500

Small Stable Diffusion v0 is a compact Stable Diffusion checkpoint for text-to-image generation. C500 and A100 use the same FP16 components and generate 512 × 512 images with 50 DPM-Solver++ steps, guidance 7.5, an empty negative prompt, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Small Stable Diffusion v0 weights](https://huggingface.co/OFA-Sys/small-stable-diffusion-v0/tree/38e10e5e71e8fbf717a47a81e7543cd01c1a8140)

```sh
bash tianyi/platforms/MUXI_C500/small_stable_diffusion_v0/run.sh \
  --prompt 'a photograph of a sailboat on a lake' --seed 42 --output /outputs/sailboat.png
```

## Evaluation

GenEval uses the first 100 prompts and seeds 42–141. C500 and A100 both scored **0.5375**. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model small_stable_diffusion_v0
```
