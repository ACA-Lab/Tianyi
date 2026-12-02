# OmniGenXL NSFW/SFW

Generate a prompt on one A100.

```sh
bash tianyi/models/omnigenxl_nsfw_sfw/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/omnigenxl_nsfw_sfw/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/stablediffusionapi/omnigenxl-nsfw-sfw/tree/9261db8950d1d9a14642a1c355ecf4d34b4a479b) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model omnigenxl_nsfw_sfw
```

The archived detector recorded 80/80 for single objects and 14/20 for two objects. The mean category accuracy is **0.85**. [GenEval protocol](../../../evaluation/geneval/README.md)
