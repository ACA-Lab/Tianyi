# BG Visual Novel v0.3 on MetaX C500

BG Visual Novel v0.3 is a Stable Diffusion checkpoint for visual novel backgrounds.
The C500 launcher shares the A100 inference code. Both platforms use
FP16, 512 × 512 output, 50 PNDM steps, guidance 7.5 and CPU-seeded noise.
[Published checkpoint](https://huggingface.co/vinesmsuic/bg-visualnovel-v03/tree/4fe98d1d8d6b0b518fe40023e1c5c06e171edaa6)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/bg_visualnovel_v03/run.sh \
  --prompt 'an empty café overlooking a tree-lined street' --seed 42 \
  --output /outputs/bg_visualnovel_v03/cafe.png
```

Evaluate the same 100 prompts and seeds as A100. With the same GenEval
scorer, C500 scored **0.54375** and A100 scored **0.55000**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bg_visualnovel_v03
```
