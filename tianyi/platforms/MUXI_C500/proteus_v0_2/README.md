# Proteus v0.2 on MetaX C500

Proteus v0.2 is an SDXL checkpoint for text-to-image generation. The C500 entry point reuses the A100 pipeline and the author's FP16 VAE.
Both platforms use the author's Diffusers settings with 50 KDPM2 ancestral steps, guidance 7.5, the same negative prompt and a GPU random generator at 1024 × 1024.
[Author’s FP16 VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/tree/207b116dae70ace3637169f1ddd2434b91b3a8cd)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/proteus_v0_2/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/proteus_v0_2/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.925**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model proteus_v0_2
```
