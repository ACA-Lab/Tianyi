# Arcane Diffusion on MetaX C500

Arcane Diffusion is a Stable Diffusion checkpoint for illustrations inspired by Arcane. C500 shares the A100 pipeline and the same published FP16 components.
Both platforms use 512 × 512 images, 50 LMS steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/nitrosocke/Arcane-Diffusion/tree/c7d9af168e4885816a62e50f2c5dfb38419f0cb3)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/arcane_diffusion/run.sh \
  --prompt 'a portrait of a mechanic in a workshop' --seed 42 \
  --output /outputs/arcane_diffusion/mechanic.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.59375**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model arcane_diffusion
```
