# Epic Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/epic_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/epic_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, DPMSolverMultistepScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/johnslegers/epic-diffusion/tree/1e092ea9beb780df1f504ddde34fe78a13cb0fb9) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model epic_diffusion
```

The archived results give 79/80 correct single-object prompts and 7/20 correct two-object prompts. The mean of the two category accuracies is **0.66875**. [GenEval protocol](../../../evaluation/geneval/README.md)
