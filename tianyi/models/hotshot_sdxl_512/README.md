# Hotshot SDXL-512

Generate a prompt on one A100.

```sh
bash tianyi/models/hotshot_sdxl_512/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hotshot_sdxl_512/bench.png
```

The archived run loaded the complete SDXL component snapshot in FP16. It used EulerDiscreteScheduler, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/hotshotco/SDXL-512/tree/f2710b284a1c0a8b28dfffc3797cc82cb6ec09fe) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model hotshot_sdxl_512
```

The archived detector recorded 79/80 for single objects and 10/20 for two objects. The mean category accuracy is **0.74375**. [GenEval protocol](../../../evaluation/geneval/README.md)
