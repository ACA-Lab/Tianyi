# FLUX The Point LoRA

Apply the The Point LoRA to FLUX.1-dev on one A100. The archived settings used FP16 with model CPU offload and FP32 VAE decoding, 1024 × 1024 pixels and 28 steps. Guidance was 3.5 with a CPU generator. [Adapter](https://huggingface.co/alvdansen/the-point-flux/tree/e37a513324a1f8921e70ee3474080173b26a8cc5) · [Sampling settings](config.json)

```sh
bash tianyi/models/the_point_flux/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/the_point_flux/bench.png
```

GenEval accepted 75/80 single-object images and 14/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.81875**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model the_point_flux
```
