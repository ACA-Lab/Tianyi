# Protogen x5.8

Generate a single image on an A100.

```sh
bash tianyi/models/protogen_x5_8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/protogen_x5_8/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/darkstorm2150/Protogen_x5.8_Official_Release/tree/9e9ff27a0b5bbbaaa6aa911532d8cc3624587824) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model protogen_x5_8
```

The archived results give 79/80 correct single-object prompts and 10/20 correct two-object prompts. The mean of the two category accuracies is **0.74375**. [GenEval protocol](../../../evaluation/geneval/README.md)
