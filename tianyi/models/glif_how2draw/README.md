# FLUX How2Draw LoRA

Apply the How2Draw LoRA to FLUX.1-dev on one A100. The archived settings used FP16 on the GPU with FP32 VAE decoding, 1024 × 1024 pixels, 28 steps and a 512-token T5 limit. Guidance was 3.5 with a CPU generator. [Adapter](https://huggingface.co/glif/how2draw/tree/485c751ecf99e3f04e69b58d363f2c3bb9a76fa4) · [Sampling settings](config.json)

```sh
bash tianyi/models/glif_how2draw/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/glif_how2draw/bench.png
```

GenEval accepted 78/80 single-object images and 19/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.9625**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model glif_how2draw
```
