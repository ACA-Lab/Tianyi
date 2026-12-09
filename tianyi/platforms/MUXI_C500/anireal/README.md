# AniReal on MetaX C500

AniReal is a Stable Diffusion checkpoint for anime-style images. C500 reuses the A100 loader with the same FP16 weights, VAE from the checkpoint and CLIP components.
Both platforms use 512 × 512 images, 50 DDIM steps, guidance 7.5 and a CPU random generator.
[Published CLIP components](https://huggingface.co/unsloth/FLUX.1-schnell/tree/9df3faa7ae3b6ddf0b2b69bb78616372897cc65c)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/anireal/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/anireal/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.71875** and A100 scored **0.725**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anireal
```
