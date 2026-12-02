# Emoji Diffusion

Generate an image on one A100.

```sh
bash tianyi/models/emoji_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/emoji_diffusion/bench.png
```

The archived loader used the FP16 Diffusers pipeline with the checkpoint's PNDMScheduler. Its sampling configuration specifies 512 × 512 images, 50 steps, guidance 7.5 and a CPU random generator. [Published model](https://huggingface.co/valhalla/emoji-diffusion/tree/590d926ba61e02781bfd4935112015d4432f501d) · [Sampling parameters](config.json)

Run the full 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model emoji_diffusion
```

The archived detector scored 72/80 for single objects and 9/20 for two objects. The mean category accuracy is **0.675**. [GenEval protocol](../../../evaluation/geneval/README.md)
