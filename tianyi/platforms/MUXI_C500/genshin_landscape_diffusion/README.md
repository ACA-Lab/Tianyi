# Genshin Landscape Diffusion on MetaX C500

This DreamBooth checkpoint generates landscapes in the style of Genshin Impact. The runner adds the author's `ggenshin landscape` phrase to each prompt.
Both platforms encode text on the CPU in FP16 and generate 512 × 512 images on the GPU with 50 DDIM steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/Apocalypse-19/Genshin-Landscape-Diffusion/tree/74388a13f4c70119f2e44e8c9a30d090e658451b)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/genshin_landscape_diffusion/run.sh \
  --prompt 'a mountain village in the morning' --seed 42 \
  --output /outputs/genshin_landscape_diffusion/village.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.54375**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model genshin_landscape_diffusion
```
