# Evt V2

Generate a single image on an A100.

```sh
bash tianyi/models/evt_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/evt_v2/bench.png
```

The archived run loaded the Diffusers components in FP16, then used its bundled VAE in FP32 for decoding. It used 50 steps, guidance scale 7.5, DDIMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/haor/Evt_V2/tree/bdfa477921d1df6704633c34772f27daa1137da4) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model evt_v2
```

The archived results give 74/80 correct single-object prompts and 13/20 correct two-object prompts. The mean of the two category accuracies is **0.7875**. [GenEval protocol](../../../evaluation/geneval/README.md)
