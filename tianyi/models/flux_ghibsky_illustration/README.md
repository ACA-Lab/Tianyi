# FLUX Ghibsky Illustration LoRA

Apply the Ghibsky Illustration LoRA to FLUX.1-dev on one A100. The archived settings used FP16 with model CPU offload and FP32 VAE decoding, 1024 × 1024 pixels and 28 steps. Guidance was 3.5 with a CPU generator. The recorded adapter was `lora.safetensors` from the Ghibsky repository. [Adapter](https://huggingface.co/aleksa-codes/flux-ghibsky-illustration/tree/0b7df1ab6b8e34c814be68c13a64b57f37213aeb) · [Sampling settings](config.json)

```sh
bash tianyi/models/flux_ghibsky_illustration/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_ghibsky_illustration/bench.png
```

GenEval accepted 79/80 single-object images and 14/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.84375**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_ghibsky_illustration
```
