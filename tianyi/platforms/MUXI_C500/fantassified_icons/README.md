# Fantassified Icons on MetaX C500

Fantassified Icons is a Stable Diffusion checkpoint for illustrated fantasy icons. Both platforms use the same published FP16 components.
The shared pipeline uses 512 × 512 images, 50 DDIM steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/proxima/fantassified_icons/tree/84610a6a550ba13e350767c162b4cdfd26872124)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/fantassified_icons/run.sh \
  --prompt 'an illustrated game icon of a silver shield' --seed 42 \
  --output /outputs/fantassified_icons/shield.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.6** and A100 scored **0.625**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fantassified_icons
```
