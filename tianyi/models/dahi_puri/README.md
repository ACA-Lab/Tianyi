# Dahi Puri

Generate an image on one A100.

```sh
bash tianyi/models/dahi_puri/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dahi_puri/bench.png
```

The archived loader used the FP16 Diffusers pipeline with the checkpoint's PNDMScheduler. Its sampling configuration specifies 512 × 512 images, 50 steps, guidance 7.5 and a CPU random generator. [Published model](https://huggingface.co/Ducco/Dahi-Puri/tree/8ab3152d6c54c54dab2f55e7bcaf67ec970f5c65) · [Sampling parameters](config.json)

Run the full 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model dahi_puri
```

The archived detector scored 79/80 for single objects and 6/20 for two objects. The mean category accuracy is **0.64375**. [GenEval protocol](../../../evaluation/geneval/README.md)
