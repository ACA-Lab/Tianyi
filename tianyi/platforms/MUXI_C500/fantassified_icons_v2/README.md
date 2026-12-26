# Fantassified Icons v2 on MetaX C500

Fantassified Icons v2 is a Stable Diffusion checkpoint for fantasy icons. C500 and A100 use the same published FP16 components.
Both platforms use 512 × 512 images, 50 DPM-Solver++ multistep steps, guidance 7.5 and CPU-generated noise.
[Published checkpoint](https://huggingface.co/proximasanfinetuning/fantassified_icons_v2/tree/0e24eb05fe95b9acdff7cd1a16a2cd6928646d12)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/fantassified_icons_v2/run.sh \
  --prompt 'a fantasy icon of a potion bottle with a brass stopper' --seed 42 \
  --output /outputs/fantassified_icons_v2/potion.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.44375** and A100 scored **0.43125**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fantassified_icons_v2
```
