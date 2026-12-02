# Protogen Infinity

Generate a single image on an A100.

```sh
bash tianyi/models/protogen_infinity/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/protogen_infinity/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/darkstorm2150/Protogen_Infinity_Official_Release/tree/1b82f8760aa3478f30d1845d2a0c1c554f158e75) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model protogen_infinity
```

The archived results give 80/80 correct single-object prompts and 11/20 correct two-object prompts. The mean of the two category accuracies is **0.775**. [GenEval protocol](../../../evaluation/geneval/README.md)
