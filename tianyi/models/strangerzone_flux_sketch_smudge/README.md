# FLUX Sketch Smudge LoRA

Apply the Sketch Smudge LoRA to FLUX.1-dev on one A100. The archived settings used FP16 on the GPU with FP32 VAE decoding, 1024 × 1024 pixels, 28 steps and a 512-token T5 limit. Guidance was 3.5 with a CPU generator. [Adapter](https://huggingface.co/strangerzonehf/Flux-Sketch-Smudge-LoRA/tree/85e533b721630e176782e4f76c748ba2cea70d66) · [Sampling settings](config.json)

```sh
bash tianyi/models/strangerzone_flux_sketch_smudge/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/strangerzone_flux_sketch_smudge/bench.png
```

GenEval accepted 80/80 single-object images and 17/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.925**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model strangerzone_flux_sketch_smudge
```
