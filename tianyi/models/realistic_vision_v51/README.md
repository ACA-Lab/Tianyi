# Realistic Vision v5.1

Generate a single image on an A100.

```sh
bash tianyi/models/realistic_vision_v51/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/realistic_vision_v51/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/stablediffusionapi/realistic-vision-v51/tree/19e3643d7d963c156d01537188ec08f0b79a514a) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model realistic_vision_v51
```

The archived results give 80/80 correct single-object prompts and 12/20 correct two-object prompts. The mean of the two category accuracies is **0.8**. [GenEval protocol](../../../evaluation/geneval/README.md)
