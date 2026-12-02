# Disco Diffusion Style

Generate an image on one A100.

```sh
bash tianyi/models/disco_diffusion_style/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/disco_diffusion_style/bench.png
```

The archived loader used the FP16 Diffusers pipeline with the checkpoint's PNDMScheduler. Its sampling configuration specifies 512 × 512 images, 50 steps, guidance 7.5 and a CPU random generator. [Published model](https://huggingface.co/sd-dreambooth-library/disco-diffusion-style/tree/c1bbf9c8e7f66099e8bb402ece196a36651aa640) · [Sampling parameters](config.json)

Run the full 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model disco_diffusion_style
```

The archived detector scored 79/80 for single objects and 6/20 for two objects. The mean category accuracy is **0.64375**. [GenEval protocol](../../../evaluation/geneval/README.md)
