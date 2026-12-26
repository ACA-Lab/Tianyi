# Open Genmoji on MLU590

[Open Genmoji](https://huggingface.co/EvanZhouDev/open-genmoji/tree/88f78a02449c223e5a0adf0397dea597cc40b7b0) draws emoji with the Diverse Emoji LoRA. The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) and the LoRA. The [LoRA author](https://huggingface.co/caspersimon/Diverse-Emoji) trained at 160 × 160. Include `emoji` in custom prompts.

## Inference

Run from the repository root. The MLU590 computes in BF16. Model CPU offload moves each component to the device when needed. Sampling uses 20 FlowMatch Euler steps, guidance 3.5 and 160 × 160 output. The MLU uses Philox to approximate the A100’s initial BF16 noise.

```sh
bash tianyi/platforms/MLU_590/open_genmoji/run.sh --prompt 'emoji of a fox holding a sunflower' --seed 42 --output /outputs/open_genmoji.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/) uses the first 100 prompts unchanged and device seeds 42–141. The same CPU detector scored 0.78750 on the A100 images and 0.75625 on the MLU590 images.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model open_genmoji
```
