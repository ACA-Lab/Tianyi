# FLUX Claude Monet LoRA

Apply the Claude Monet LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/openfree/claude-monet/tree/41ba142d73894bccfb630f863414107205ac6bf7) · [Sampling settings](config.json)

```sh
bash tianyi/models/openfree_flux_claude_monet/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/openfree_flux_claude_monet/bench.png
```

GenEval accepted 80/80 single-object images and 16/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.9**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model openfree_flux_claude_monet
```
