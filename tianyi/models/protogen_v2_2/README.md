# Protogen v2.2

Generate a single image on an A100.

```sh
bash tianyi/models/protogen_v2_2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/protogen_v2_2/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/darkstorm2150/Protogen_v2.2_Official_Release/tree/043ab2cb4cfab11404b8fa9cd683b12118920c00) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model protogen_v2_2
```

The archived results give 79/80 correct single-object prompts and 11/20 correct two-object prompts. The mean of the two category accuracies is **0.76875**. [GenEval protocol](../../../evaluation/geneval/README.md)
