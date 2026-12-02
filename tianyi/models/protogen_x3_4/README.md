# Protogen x3.4

Generate a single image on an A100.

```sh
bash tianyi/models/protogen_x3_4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/protogen_x3_4/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/darkstorm2150/Protogen_x3.4_Official_Release/tree/f2e5e212b41ddc7a71a5972346c6b0978bf7b7a2) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model protogen_x3_4
```

The archived results give 79/80 correct single-object prompts and 13/20 correct two-object prompts. The mean of the two category accuracies is **0.81875**. [GenEval protocol](../../../evaluation/geneval/README.md)
