# SDXL M3LT on MetaX C500

[M3LT](https://huggingface.co/alvdansen/m3lt) is a text-to-image LoRA for
SDXL 1.0. The FP16 pipeline applies the adapter at scale 1.0.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated render node. The first run
downloads the [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
and M3LT adapter from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/sdxl_m3lt/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl_m3lt/bench.png
```

The [A100 configuration](../../../models/sdxl_m3lt/config.json) uses
512 × 512 images, 20 Euler steps, guidance 5 and the negative prompt
`bad, messy, ugly`.

C500 tiles the base projections in CLIP-G and the UNet. The LoRA keeps
its original scale.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores 100 prompts
with seeds 42–141. The score averages both category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_m3lt
```
