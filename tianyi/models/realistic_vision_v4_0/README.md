# Realistic Vision v4.0

Generate a single image on an A100.

```sh
bash tianyi/models/realistic_vision_v4_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/realistic_vision_v4_0/bench.png
```

The archived run loaded the text encoder and denoiser in FP16 and decoded latents with the bundled VAE in FP32. It used 50 steps, guidance scale 7.5, DEISMultistepScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/SG161222/Realistic_Vision_V4.0_noVAE/tree/1685907c0283c7278ba26c5fe561506f564b48d3) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model realistic_vision_v4_0
```

The archived results give 80/80 correct single-object prompts and 14/20 correct two-object prompts. The mean of the two category accuracies is **0.85**. [GenEval protocol](../../../evaluation/geneval/README.md)
