# Nilaier Waifu Diffusers on MetaX C500

Nilaier Waifu Diffusers generates anime-style images from text prompts.
Both platforms use the published FP16 components, 512 × 512 output,
50 PNDM steps, guidance scale 7.5 and a seeded CPU generator.
[Published checkpoint](https://huggingface.co/Nilaier/Waifu-Diffusers/tree/18564cece2475437b1182218562d482e54522931)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/nilaier_waifu_diffusers/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/nilaier_waifu_diffusers/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.6375** and A100 scored **0.63125**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nilaier_waifu_diffusers
```
