# Hanbok FLUX LoRA

Load the Hanbok adapter on FLUX.1-dev using FP16 with model CPU offload and FP32 VAE decoding on one A100. The archived run used 1024 × 1024 pixels, 28 steps, guidance 3.5, a 256-token maximum and a CPU generator. [Published weights](https://huggingface.co/seawolf2357/hanbok/tree/50baf043eb36e5c73cb91dbb9bdd9549a09bb592) · [Sampling settings](config.json)

```sh
bash tianyi/models/flux_hanbok_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_hanbok_lora/bench.png
```

GenEval accepted 78/80 single-object and 15/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.8625**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_hanbok_lora
```
