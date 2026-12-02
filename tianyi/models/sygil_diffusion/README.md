# Sygil Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/sygil_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sygil_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, then used its bundled VAE in FP32 for decoding. It used 50 steps, guidance scale 7.5, EulerDiscreteScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/Sygil/Sygil-Diffusion/tree/75d3a90517684db7100bb912e2cd95a87e5ae82a) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model sygil_diffusion
```

The archived results give 76/80 correct single-object prompts and 6/20 correct two-object prompts. The mean of the two category accuracies is **0.625**. [GenEval protocol](../../../evaluation/geneval/README.md)
