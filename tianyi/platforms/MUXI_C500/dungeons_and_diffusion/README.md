# Dungeons-and-Diffusion on MetaX C500

Dungeons-and-Diffusion is a Stable Diffusion checkpoint for fantasy illustrations. It generates 512 × 512 images with 20 requested PNDM steps and guidance 7.5. Both platforms load the original FP16 weights. On C500 the UNet convolutions compute in FP32 and return FP16 activations. The runner downloads the pinned checkpoint on first use. [Dungeons-and-Diffusion weights](https://huggingface.co/0xJustin/Dungeons-and-Diffusion/tree/5f3dc2e54780002eba1ffe77a8868b31a506e4b3)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/dungeons_and_diffusion/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/dungeons.png
```

## Evaluation

C500 and A100 both scored **0.59375** on the 100-prompt GenEval run. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dungeons_and_diffusion
```
