# Heartsync NSFW Uncensored on MetaX C500

Heartsync's SDXL checkpoint generates an image from a text prompt. It uses the same FP16 weights as A100, including the VAE weights published with SSD-1B. Both platforms generate 768 × 768 images in 20 Euler steps with guidance 7 and a seeded GPU generator. [Checkpoint](https://huggingface.co/Heartsync/NSFW-Uncensored/tree/bb9557b6ffc57b1353ae94685e2650f307b4c19a) · [VAE weights](https://huggingface.co/segmind/SSD-1B/blob/60987f37e94cd59c36b1cba832b9f97b57395a10/vae/diffusion_pytorch_model.safetensors)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the weights. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/nsfw_uncensored/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Keep the C500 available for both image generation and GenEval scoring.

The evaluator scores object presence and object counts on the 100 fixed GenEval prompts. C500 scored **0.55625** and A100 scored **0.57500**. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nsfw_uncensored
```
