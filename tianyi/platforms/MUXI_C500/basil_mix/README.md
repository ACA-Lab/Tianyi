# Basil Mix on MetaX C500

[Basil Mix](https://huggingface.co/nuigurumi/basil_mix/tree/f2f4a8eb662416f9242e46d6df988157b04c9b7b)
is a Stable Diffusion model for realistic portraits.

## Inference

Build the [shared C500 image](../README.md#setup) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads
Basil Mix and the recommended [MSE VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse-original)
from Hugging Face. The FP16 pipeline uses 50 PNDM steps, guidance 7.5 and
CPU-generated noise for 512 × 512 images.

```sh
bash tianyi/platforms/MUXI_C500/basil_mix/run.sh \
  --prompt 'a portrait in soft window light' --seed 42 \
  --output /outputs/basil_mix/portrait.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The evaluator averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model basil_mix
```
