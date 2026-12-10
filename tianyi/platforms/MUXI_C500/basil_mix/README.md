# Basil Mix on MetaX C500

Basil Mix is a Stable Diffusion checkpoint for photographic portraits. C500 and A100 use the same published FP16 components.
The shared pipeline uses 512 × 512 images, 50 PNDM steps, guidance 7.5 and CPU-generated noise.
[Published checkpoint](https://huggingface.co/nuigurumi/basil_mix/tree/f2f4a8eb662416f9242e46d6df988157b04c9b7b)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/basil_mix/run.sh \
  --prompt 'a portrait in soft window light' --seed 42 \
  --output /outputs/basil_mix/portrait.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.7375** and A100 scored **0.75625**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model basil_mix
```
