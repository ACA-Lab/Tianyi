# Rae Diffusion XL v2

Generate a prompt on one A100.

```sh
bash tianyi/models/rae_diffusion_xl_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/rae_diffusion_xl_v2/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/Raelina/Rae-Diffusion-XL-V2/tree/98624df9b2a3ee51d19e52bec61bdccd93339995) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model rae_diffusion_xl_v2
```

The archived detector recorded 62/80 for single objects and 4/20 for two objects. The mean category accuracy is **0.4875**. [GenEval protocol](../../../evaluation/geneval/README.md)
