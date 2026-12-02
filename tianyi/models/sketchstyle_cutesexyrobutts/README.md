# Sketchstyle Cutesexyrobutts

Generate a single image on an A100.

```sh
bash tianyi/models/sketchstyle_cutesexyrobutts/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sketchstyle_cutesexyrobutts/bench.png
```

The archived run loaded the published Diffusers components, including the bundled VAE, in FP16. It used the EulerAncestralDiscrete scheduler, 30 steps, guidance scale 7 and a CUDA generator for 512 × 512 images. The negative prompt in the configuration is applied to every input. [Published model](https://huggingface.co/cosc/sketchstyle-cutesexyrobutts/tree/b564934fb0f65ce5c47e51a44cfa47681323558d) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model sketchstyle_cutesexyrobutts
```

The archived results give 56/80 correct single-object prompts and 3/20 correct two-object prompts. The mean of the two category accuracies is **0.425**. [GenEval protocol](../../../evaluation/geneval/README.md)
