# SynthwavePunk v2

Generate a single image on an A100.

```sh
bash tianyi/models/synthwave_punk_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/synthwave_punk_v2/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/ItsJayQz/SynthwavePunk-v2/tree/2dbc6632dd99973fc32799fbe8d0f9c58b6f8bda) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model synthwave_punk_v2
```

The archived results give 76/80 correct single-object prompts and 8/20 correct two-object prompts. The mean of the two category accuracies is **0.675**. [GenEval protocol](../../../evaluation/geneval/README.md)
