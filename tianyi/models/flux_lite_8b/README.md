# FLUX.1 Lite 8B

The archived run loaded the publisher’s Diffusers checkpoint on two A100s. The transformer and FP32 VAE ran on the first GPU. The two FP16 text encoders ran on the second. VAE tiling and slicing were enabled. Sampling used 1024 × 1024 pixels, 28 steps, guidance 3.5 and a CPU generator. [Checkpoint](https://huggingface.co/Freepik/flux.1-lite-8B/tree/16b9373dd3d05bc5f125558f5e2b8470fbb873e8) · [Sampling settings](config.json)

```sh
bash tianyi/models/flux_lite_8b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_lite_8b/bench.png
```

GenEval accepted 79/80 single-object and 14/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.84375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_lite_8b
```
