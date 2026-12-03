# FLUX Eric Cat LoRA

Apply the Eric Cat LoRA to FLUX.1-dev on one A100. The archived settings used FP16 on the GPU with FP32 VAE decoding, 1024 × 1024 pixels, 28 steps and a 512-token T5 limit. Guidance was 3.5 with a CPU generator. [Adapter](https://huggingface.co/ginipick/flux-lora-eric-cat/tree/c82cfae7839396f698cbb6c9937af3c447b90f62) · [Sampling settings](config.json)

```sh
bash tianyi/models/flux_eric_cat/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_eric_cat/bench.png
```

GenEval accepted 77/80 single-object images and 17/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.90625**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_eric_cat
```
