# Pattern Diffusion

Generate an image on one A100.

```sh
bash tianyi/models/pattern_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pattern_diffusion/bench.png
```

The archived loader used the FP16 Diffusers pipeline with the checkpoint's DDIMScheduler. Its sampling configuration specifies 512 × 512 images, 50 steps, guidance 7.5 and a CPU random generator. [Published model](https://huggingface.co/Arrexel/pattern-diffusion/tree/89dbf0d25ec8621d880bfa07edf8275cb1e176d6) · [Sampling parameters](config.json)

Run the full 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model pattern_diffusion
```

The archived detector scored 9/80 for single objects and 0/20 for two objects. The mean category accuracy is **0.05625**. [GenEval protocol](../../../evaluation/geneval/README.md)
