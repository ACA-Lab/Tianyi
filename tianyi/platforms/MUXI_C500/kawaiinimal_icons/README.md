# Kawaiinimal Icons on MetaX C500

Kawaiinimal Icons is a Stable Diffusion checkpoint for minimal cartoon icons. Both platforms load the same published FP16 components.
The shared pipeline uses 512 × 512 images, 50 PNDM steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/proxima/kawaiinimal-icons/tree/ac989f328ec9fae5305dbdc77ec84773cc4e2140)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/kawaiinimal_icons/run.sh \
  --prompt 'a minimal cartoon icon of a sleeping cat' --seed 42 \
  --output /outputs/kawaiinimal_icons/cat.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.6375**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kawaiinimal_icons
```
