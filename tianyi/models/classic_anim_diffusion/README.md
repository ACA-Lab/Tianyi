# Classic Animation Diffusion

Generate an image on one A100.

```sh
bash tianyi/models/classic_anim_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/classic_anim_diffusion/bench.png
```

The archived loader used the FP16 Diffusers pipeline with the checkpoint's PNDMScheduler. Its sampling configuration specifies 512 × 512 images, 50 steps, guidance 7.5 and a CPU random generator. [Published model](https://huggingface.co/nitrosocke/classic-anim-diffusion/tree/2a87c712e950fd8b77b2b702a8b707adddf5fa69) · [Sampling parameters](config.json)

Run the full 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model classic_anim_diffusion
```

The archived detector scored 77/80 for single objects and 4/20 for two objects. The mean category accuracy is **0.58125**. [GenEval protocol](../../../evaluation/geneval/README.md)
