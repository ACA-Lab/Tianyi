# ChilloutMix

Generate an image on one A100.

```sh
bash tianyi/models/chilloutmix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/chilloutmix/bench.png
```

The archived loader used the FP16 Diffusers pipeline with the checkpoint's PNDMScheduler. Its sampling configuration specifies 512 × 512 images, 50 steps, guidance 7.5 and a CPU random generator. [Published model](https://huggingface.co/emilianJR/chilloutmix_NiPrunedFp32Fix/tree/4688d3087e95035d798c2b65cc89eeefcb042906) · [Sampling parameters](config.json)

Run the full 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model chilloutmix
```

The archived detector scored 79/80 for single objects and 11/20 for two objects. The mean category accuracy is **0.76875**. [GenEval protocol](../../../evaluation/geneval/README.md)
