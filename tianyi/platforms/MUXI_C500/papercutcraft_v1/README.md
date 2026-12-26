# PaperCutCraft v1 on MetaX C500

PaperCutCraft v1 is a Stable Diffusion checkpoint for paper-cut illustrations. Both platforms load the same published FP16 components.
The shared pipeline uses 512 × 512 images, 50 DDIM steps, guidance 7.5 and CPU-generated noise.
[Published checkpoint](https://huggingface.co/OlafII/papercutcraft-v1/tree/b17b76ceeba7c73dea8b92ee3e457bdda916532f)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/papercutcraft_v1/run.sh \
  --prompt 'paper-cut illustration of a fox under a tree' --seed 42 \
  --output /outputs/papercutcraft_v1/fox.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.71875** and A100 scored **0.69375**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model papercutcraft_v1
```
