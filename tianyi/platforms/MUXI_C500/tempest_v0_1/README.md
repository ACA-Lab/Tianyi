# Tempest v0.1 on MetaX C500

Tempest v0.1 is an SDXL checkpoint for text-to-image generation. C500 uses the same FP16 pipeline as A100.
Both platforms generate 512 × 512 images with 50 Euler steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/dataautogpt3/TempestV0.1/tree/743c36cabec61910d62c25ad3b131c0f92ed8c47)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/tempest_v0_1/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/tempest_v0_1/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.84375** and A100 scored **0.8375**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model tempest_v0_1
```
