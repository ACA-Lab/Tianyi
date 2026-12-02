# Evt V4 Preview

Generate a single image on an A100.

```sh
bash tianyi/models/evt_v4_preview/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/evt_v4_preview/bench.png
```

The archived run loaded the Diffusers components in FP16, then used its bundled VAE in FP32 for decoding. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/haor/Evt_V4-preview/tree/e15a21dec14e2555792dca28c19f5d6ba44c0bd6) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model evt_v4_preview
```

The archived results give 64/80 correct single-object prompts and 9/20 correct two-object prompts. The mean of the two category accuracies is **0.625**. [GenEval protocol](../../../evaluation/geneval/README.md)
