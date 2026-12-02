# Evt V3

Generate a single image on an A100.

```sh
bash tianyi/models/evt_v3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/evt_v3/bench.png
```

The archived run loaded the Diffusers components in FP16, then used its bundled VAE in FP32 for decoding. It used 50 steps, guidance scale 7.5, DDIMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/haor/Evt_V3/tree/7c7acce57a0e5fc45f96c35a0061010cfb8e844f) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model evt_v3
```

The archived results give 69/80 correct single-object prompts and 7/20 correct two-object prompts. The mean of the two category accuracies is **0.60625**. [GenEval protocol](../../../evaluation/geneval/README.md)
